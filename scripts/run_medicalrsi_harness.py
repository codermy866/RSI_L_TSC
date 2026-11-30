"""Evaluate MedicalRSI-inspired acquisition rules with a frozen cervical PPO solver."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
import os
from pathlib import Path

import joblib
import numpy as np
from sb3_contrib import MaskablePPO
import torch
from threadpoolctl import threadpool_limits

from rsi_tsc.benchmark import summarize
from rsi_tsc.data import GROUPS, file_sha256, load_cohort
from rsi_tsc.replay import CaseReplay, run_case
from rsi_tsc.report import metrics, paired_intervals, select_threshold, write_csv
from rsi_tsc.run import ppo_policy

ROOT = Path("research/retrospective/pathology")
SOLVER = "ppo_recoverable"
HARNESS = "source_selected_harness"
RULES = list(product(("first", "last", "stop"), range(len(GROUPS)), (0.15, 1.0)))
TOP_K = 4
MIN_GAIN = 0.001
HISTORICAL = {"jingzhou", "shiyan"}


def with_rule(model, solver, env, patient, threshold, rule):
    stage, modality, radius = rule
    changed = False

    def choose(env, observation):
        nonlocal changed
        action = solver(env, observation)
        if changed or abs(env.probability - threshold) > radius:
            return action
        triggers = {"first": action != env.stop and env.calls == 0,
                    "last": action != env.stop and env.calls == env.budget - 1,
                    "stop": action == env.stop}
        if not triggers[stage] or action in env.cohort.groups[modality]:
            return action
        mask = np.zeros_like(env.action_masks())
        slots = env.cohort.groups[modality]
        mask[slots] = env.action_masks()[slots]
        if mask.any():
            changed = True
            action, _ = model.predict(observation, deterministic=True, action_masks=mask)
            return action.item()
        return action

    episode = run_case(env, patient, choose)
    return episode, changed


def play(model, solver, env, patients, threshold, rule=None):
    probabilities, calls, changes = [], [], []
    for patient in patients:
        if rule is None:
            episode, changed = run_case(env, patient, solver), False
        else:
            episode, changed = with_rule(model, solver, env, patient, threshold, rule)
        probabilities.append(episode.probability)
        calls.append(len(episode.actions))
        changes.append(changed)
    return np.array(probabilities), np.array(calls), np.array(changes)


def utility(labels, results, threshold, cost):
    scores, calls, _ = results
    correct = (scores >= threshold) == labels
    process = 1 - (scores - labels) ** 2 - cost * calls
    return 0.5 * (correct + process)


def balanced_gain(labels, delta):
    return float(np.mean([delta[labels == label].mean() for label in np.unique(labels)]))


def rule_name(rule):
    if rule is None:
        return "none"
    stage, modality, radius = rule
    return f"{stage}:{GROUPS[modality]}:{'near' if radius < 1 else 'all'}"


def experiment(task):
    job, phase = task
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        return evaluate_fold(job, phase)


def evaluate_fold(job, phase):
    path = Path(job["run"])
    mode = path.parent.name
    fold = path / "fold_01"
    manifest = json.loads((path / "run.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError(f"Incomplete source benchmark at {path}.")
    cfg = manifest["config"]
    data = Path(f"research/data/real/pathology/{phase}_{mode}.jsonl")
    if file_sha256(data) != manifest["dataset_sha256"]:
        raise ValueError(f"The archived cohort differs at {path}.")
    cohort = load_cohort(data, cfg)
    split = json.loads((fold / "split.json").read_text())
    index = {patient: i for i, patient in enumerate(cohort.ids)}
    train, dev, test = (np.array([index[p] for p in split[name]]) for name in ("train", "development", "test"))
    if set(train) & set(dev) or set(train) & set(test) or set(dev) & set(test):
        raise ValueError("Unexpected overlap in source calibrations.")
    budget, seed = manifest["budget"], manifest["seeds"][0]
    source_centers = set(cohort.centers[np.r_[train, dev]])
    test_centers = set(cohort.centers[test])
    if source_centers & test_centers or test_centers != set(manifest["centers"]):
        raise ValueError("Unexpected source/target center overlap or coverage.")
    reader = joblib.load(fold / "reader.joblib")
    model = MaskablePPO.load(fold / SOLVER / "final.zip", device="cpu")
    env = CaseReplay(cohort, reader, train, budget, cfg)
    solver = ppo_policy(model)
    base_dev = play(model, solver, env, dev, None)
    threshold = select_threshold(cohort.labels[dev], base_dev[0], cfg["specificity_target"])
    labels_train = cohort.labels[train]
    baseline_train = play(model, solver, env, train, threshold)
    failures = ((baseline_train[0] >= threshold) != labels_train)
    failed_train = train[failures]
    candidates = []
    if failed_train.size:
        baseline_failure = tuple(x[failures] for x in baseline_train)
        y = labels_train[failures]
        original = utility(y, baseline_failure, threshold, cfg["call_cost"])
        for rule in RULES:
            if not cohort.available[train][:, cohort.groups[rule[1]]].any():
                continue
            attempt = play(model, solver, env, failed_train, threshold, rule)
            gain = balanced_gain(y, utility(y, attempt, threshold, cfg["call_cost"]) - original)
            candidates.append((gain, rule))
    base_loss = utility(cohort.labels[dev], base_dev, threshold, cfg["call_cost"])
    base_correct = (base_dev[0] >= threshold) == cohort.labels[dev]
    y = cohort.labels[dev]
    selected = None
    best_gain = MIN_GAIN
    audit = []
    for gain, rule in sorted(candidates, key=lambda item: -item[0])[:TOP_K]:
        result = play(model, solver, env, dev, threshold, rule)
        correct = ((result[0] >= threshold) == y).astype(float)
        delta_sens = (correct[y == 1] - base_correct[y == 1]).mean()
        delta_spec = (correct[y == 0] - base_correct[y == 0]).mean()
        delta_calls = (result[1] - base_dev[1]).mean()
        confirmed_gain = balanced_gain(y, utility(y, result, threshold, cfg["call_cost"]) - base_loss)
        passes = delta_sens >= 0 and delta_spec >= 0 and delta_calls <= 0
        if passes and confirmed_gain > best_gain:
            best_gain, selected = confirmed_gain, rule
        audit.append({
            "rule": rule_name(rule), "failure_gain": gain, "source_gain": confirmed_gain,
            "source_sensitivity_delta": float(delta_sens), "source_specificity_delta": float(delta_spec),
            "source_calls_delta": float(delta_calls), "source_overrides": int(result[2].sum()),
            "passes_constraints": bool(passes),
        })
    baseline_test = play(model, solver, env, test, threshold)
    with (path / "predictions.csv").open(newline="") as source:
        prior = {row["patient_id"]: row for row in csv.DictReader(source) if row["method"] == SOLVER}
    for patient, probability, calls in zip(test, *baseline_test[:2]):
        old = prior[str(cohort.ids[patient])]
        if (not np.isclose(probability, float(old["probability"]), rtol=0, atol=1e-12)
                or calls != int(old["calls"]) or threshold != float(old["threshold"])):
            raise ValueError(f"The frozen solver did not reproduce the existing benchmark at {path}.")
    revised_test = play(model, solver, env, test, threshold, selected) if selected is not None else baseline_test
    predictions, scores = [], []
    for method, result in [(SOLVER, baseline_test), (HARNESS, revised_test)]:
        rows = [{
            "mode": mode, "center": str(cohort.centers[patient]), "seed": seed, "budget": budget, "method": method,
            "data_kind": cohort.kind, "patient_id": str(cohort.ids[patient]),
            "cin2_plus": int(cohort.labels[patient]), "probability": float(probability),
            "prediction": int(probability >= threshold), "calls": int(calls), "override": bool(changed),
        } for patient, probability, calls, changed in zip(test, *result)]
        predictions.extend(rows)
        for center in sorted(test_centers):
            center_rows = [row for row in rows if row["center"] == center]
            scores.append({"mode": mode, "center": center, "seed": seed, "budget": budget,
                           "method": method, "data_kind": cohort.kind, **metrics(center_rows)})
    decision = {"mode": mode, "center": "+".join(sorted(test_centers)), "seed": seed, "threshold": threshold,
                "training_failures": int(failed_train.size), "proposals": len(candidates),
                "candidate_trials": audit, "selected": rule_name(selected),
                "heldout_overrides": int(revised_test[2].sum())}
    return predictions, scores, decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("development", "external"), default="development")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.phase == "external":
        if args.lock is None:
            parser.error("--lock is required for the retrospective external evaluation.")
        lock = json.loads(args.lock.read_text())
        if lock["harness_sha256"] != file_sha256(Path(__file__)):
            parser.error("The rule implementation differs from the frozen protocol.")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    jobs = [j for j in json.loads((ROOT / f"{args.phase}_jobs.json").read_text())
            if "_b4_" in Path(j["run"]).name]
    predictions, scores, decisions = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows, summaries, decision in pool.map(experiment, [(job, args.phase) for job in jobs]):
            predictions.extend(rows)
            scores.extend(summaries)
            decisions.append(decision)
            print(decision["mode"], decision["center"], decision["seed"], decision["selected"], flush=True)
    macro, intervals = [], []
    groups = sorted({(r["mode"], group_name(r["center"], args.phase)) for r in scores})
    for mode, group in groups:
        def member(row):
            return row["mode"] == mode and group_name(row["center"], args.phase) == group

        macro.extend({"mode": mode, "cohort": group, **row} for row in summarize(r for r in scores if member(r)))
        intervals.extend({"mode": mode, "cohort": group, **row} for row in paired_intervals(
            [r for r in predictions if member(r)], [(HARNESS, SOLVER)], 2000, equal_centers=True))
    write_csv(args.out / "scores_by_center.csv", scores)
    write_csv(args.out / "macro_results.csv", macro)
    write_csv(args.out / "paired_differences.csv", intervals)
    (args.out / "memory.json").write_text(json.dumps(decisions, indent=2) + "\n")
    print(f"Complete {len(jobs)} paired folds in {args.out}")


def group_name(center, phase):
    if phase == "development":
        return "development"
    return "historical_external" if center in HISTORICAL else "additional_external"


if __name__ == "__main__":
    os.umask(0o077)
    main()
