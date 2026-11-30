"""Check a cohort and benchmark a fixed set of methods across call budgets."""
import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import GROUPS, load_cohort, load_settings, make_split
from .report import write_csv
from .run import METHODS


def audit(cohort):
    for center in sorted(set(cohort.centers)):
        mask = cohort.centers == center
        available = cohort.available[mask]
        row = {"center": str(center), "patients": int(mask.sum()),
               "cin2_plus": int(cohort.labels[mask].sum()),
               "no_extra_evidence": int((~available.any(axis=1)).sum())}
        for name, slots in zip(GROUPS, cohort.groups):
            counts = available[:, slots].sum(axis=1)
            row[f"{name}_patients"] = int((counts > 0).sum())
            row[f"{name}_units"] = int(counts.sum())
        yield row


def csv_rows(path):
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as source:
            yield from csv.DictReader(source)


def summarize(center_rows):
    rows = defaultdict(list)
    for row in center_rows:
        rows[(row["data_kind"], int(row["budget"]), row["method"])].append(row)

    def nested(values, metric):
        by_center = defaultdict(list)
        for row in values:
            by_center[row["center"]].append(float(row[metric]))
        return [np.mean(v) for v in by_center.values()]

    for (kind, budget, method), values in sorted(rows.items()):
        record = {"data_kind": kind, "budget": budget, "method": method,
                  "centers": len({row["center"] for row in values}),
                  "seeds": len({row["seed"] for row in values}),
                  "patients": int(sum(nested(values, "n"))),
                  "cin2_plus": int(sum(nested(values, "positives")))}
        for metric in ("auroc", "auprc", "sensitivity", "specificity", "mean_calls"):
            available = [value for value in nested(values, metric) if np.isfinite(value)]
            record[f"mean_center_{metric}"] = float(np.mean(available)) if available else float("nan")
            record[f"centers_with_{metric}"] = len(available)
        aucs = [value for value in nested(values, "auroc") if np.isfinite(value)]
        record["worst_center_auroc"] = float(min(aucs)) if aucs else float("nan")
        record["mean_calls_per_patient"] = float(
            sum(float(row["mean_calls"]) * int(row["n"]) for row in values)
            / sum(int(row["n"]) for row in values))
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=[2, 4, 6])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--holdout", action="append", default=[])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=1024)
    parser.add_argument("--round-steps", type=int, default=512)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    cfg = load_settings(args.config)
    cohort = load_cohort(args.data, cfg)
    centers = sorted(set(cohort.centers))
    if len(centers) < 2 or set(args.holdout).difference(centers):
        parser.error("At least two centers are needed, and each named holdout must be present.")
    for seed in set(args.seeds):
        for center in set(args.holdout or centers):
            make_split(cohort, center, seed, cfg["development_fraction"])
    counts = list(audit(cohort))
    print(json.dumps({"data_kind": cohort.kind, "cohort": counts}, ensure_ascii=False, indent=2), flush=True)
    if args.check_only:
        return
    if args.out is None:
        parser.error("--out is required unless you use --check-only.")
    if min(args.budgets + [args.warmup_steps, args.round_steps, args.rounds, args.bootstrap]) <= 0:
        parser.error("Budgets, training steps, rounds and bootstrap counts must be positive.")
    if args.warmup_steps % cfg["ppo_rollout_steps"] or args.round_steps % cfg["ppo_rollout_steps"]:
        parser.error("Training steps must be divisible by ppo_rollout_steps.")
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "cohort_audit.csv", counts)
    results, pairs = [], []
    for budget in sorted(set(args.budgets)):
        target = args.out / f"budget_{budget:02}"
        command = [sys.executable, "-m", "rsi_tsc.run", "run", "--data", str(args.data),
                   "--out", str(target), "--config", str(args.config), "--budget", str(budget),
                   "--reader-budget", str(max(args.budgets)), "--rounds", str(args.rounds),
                   "--warmup-steps", str(args.warmup_steps), "--round-steps", str(args.round_steps),
                   "--bootstrap", str(args.bootstrap), "--methods", *args.methods]
        for seed in dict.fromkeys(args.seeds):
            command.extend(["--seed", str(seed)])
        for center in dict.fromkeys(args.holdout):
            command.extend(["--holdout", center])
        subprocess.run(command, check=True)
        results.extend(csv_rows(target / "scores_by_center.csv"))
        pairs.extend({"budget": budget, **row} for row in csv_rows(target / "paired_differences.csv"))
    write_csv(args.out / "benchmark_summary.csv", list(summarize(results)))
    write_csv(args.out / "paired_differences_by_budget.csv", pairs)
    print(f"Benchmark complete: {args.out / 'benchmark_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
