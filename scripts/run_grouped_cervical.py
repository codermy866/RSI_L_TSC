"""Run the shared benchmark with a grouped split for repeated examinations."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits
import torch

from rsi_tsc.data import file_sha256, load_cohort, load_settings
from rsi_tsc.replay import fit_reader
from rsi_tsc.report import write_csv
from rsi_tsc.run import METHODS, evaluate
from scripts.run_real_cohorts import dump, read_jsonl


def split_by_patient(cohort, subjects, target_centers, fraction, seed):
    target = np.isin(cohort.centers, target_centers)
    source, test = np.flatnonzero(~target), np.flatnonzero(target)
    groups = subjects[source]
    if not source.size or not test.size or set(groups).intersection(subjects[test]):
        raise ValueError("The held-out centers must be assigned disjoint patients.")
    labels = cohort.labels[source]
    _, strata = np.unique([f"{site}:{label}" for site, label in zip(cohort.centers[source], labels)],
                          return_inverse=True)
    totals = np.bincount(strata)
    candidates = GroupShuffleSplit(n_splits=32, test_size=fraction, random_state=seed)
    best = None
    best_loss = float("inf")
    for train, validation in candidates.split(source, labels, groups):
        if len(set(labels[train])) != 2 or len(set(labels[validation])) != 2:
            continue
        counts = np.bincount(strata[validation], minlength=len(totals))
        loss = np.mean((counts / totals - fraction) ** 2)
        if loss < best_loss:
            best, best_loss = (train, validation), loss
    if best is None:
        raise ValueError("No grouped source split has both outcomes on each side.")
    train, validation = best
    return source[train], source[validation], test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--reader-budget", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--holdout", action="append", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.methods = METHODS
    args.rounds, args.warmup_steps, args.round_steps = 3, 1024, 512
    config = load_settings(args.config)
    cohort = load_cohort(args.data, config)
    names = {row["patient_id"]: row["subject_id"] for row in read_jsonl(args.data)}
    subjects = np.array([names[name] for name in cohort.ids])
    split = split_by_patient(cohort, subjects, args.holdout, config["development_fraction"], args.seed)
    if args.check_only:
        print(tuple(len(part) for part in split))
        return
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest_path = args.out / "run.json"
    manifest = {
        "status": "started", "dataset_sha256": file_sha256(args.data), "data_kind": cohort.kind,
        "centers": args.holdout, "seeds": [args.seed], "methods": args.methods, "budget": args.budget,
        "reader_budget": args.reader_budget, "config": config, "patient_grouped_source_split": True,
        "rounds": args.rounds, "warmup_steps": args.warmup_steps, "round_steps": args.round_steps,
    }
    dump(manifest_path, manifest)
    fold = args.out / "fold_01"
    fold.mkdir()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        reader = fit_reader(cohort, split[0], args.reader_budget, config["masks_per_case"], args.seed)
        joblib.dump(reader, fold / "reader.joblib")
        predictions, scores, rounds = evaluate(
            cohort, reader, *split, "+".join(args.holdout), args.seed, args, config, fold)
    write_csv(args.out / "predictions.csv", predictions)
    write_csv(args.out / "scores_by_center.csv", scores)
    write_csv(args.out / "training_rounds.csv", rounds)
    manifest["status"] = "complete"
    dump(manifest_path, manifest)
    print(f"Complete: {args.out} ({cohort.kind})", flush=True)


if __name__ == "__main__":
    main()
