"""Independent LOCO workers, one per CUDA device. Run from project root."""

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .data import file_sha256, load_cohort, load_settings
from .report import paired_intervals, write_csv


def summarize(out, paths, dev):
    groups = {}
    summary = []
    for path in paths:
        with (path / "summary.csv").open() as f:
            summary.extend(csv.DictReader(f))
    write_csv(out / "folds.csv", summary)
    for r in summary:
        key = (r["scenario"], r["budget"], r["method"])
        groups.setdefault(key, {}).setdefault(r["center"], []).append(r)
    macro = []
    for (scenario, budget, method), sites in groups.items():
        row = {
            "scenario": scenario,
            "budget": budget,
            "method": method,
            "centers": len(sites),
        }
        for col in (
            "auroc",
            "auprc",
            "sensitivity",
            "specificity",
            "mean_calls",
            "early_stop",
            "utility",
        ):
            values = [np.mean([float(r[col]) for r in rows]) for rows in sites.values()]
            valid = [v for v in values if np.isfinite(v)]
            row[col] = np.mean(valid) if valid else None
            row[col + "_centers"] = len(valid)
        macro.append(row)
    write_csv(out / "macro.csv", macro)
    if dev:
        return
    pairs = [
        ("wm_two", "wm_one"),
        ("wm_two", "wm_two_raw"),
        ("ppo_world", "two"),
        ("ppo_world", "ppo"),
    ]
    rounds = json.loads((paths[0] / "protocol.json").read_text())["args"]["rounds"]
    if rounds:
        pairs.append(("joint_error" + str(rounds), "joint" + str(rounds)))
        pairs.extend(
            [("joint" + str(rounds), x) for x in ("ppo_world", "fixed" + str(rounds))]
        )
    rows = []
    for path in paths:
        with (path / "traces.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                if row["scenario"] == "original" and any(
                    row["method"] in pair for pair in pairs
                ):
                    row.pop("trace")
                    rows.append(row)
    write_csv(
        out / "paired.csv", paired_intervals(rows, pairs, 2000, equal_centers=True)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/agent6.json"))
    p.add_argument("--devices", nargs="+", default=["0", "1"])
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    p.add_argument("--centers", nargs="+")
    p.add_argument("--budget", type=int, default=4)
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--rounds", type=int, default=0)
    p.add_argument("--dev-only", action="store_true")
    p.add_argument("--shift", action="store_true")
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    if len(set(a.devices)) != len(a.devices) or len(set(a.seeds)) != len(a.seeds):
        p.error("duplicate seeds or devices")
    if a.dev_only and a.rounds:
        p.error("RSI cannot use --dev-only")
    c = load_cohort(a.data, load_settings(a.config))
    sites = sorted(set(c.centers))
    centers = a.centers or sites
    if not set(centers) <= set(sites) or len(set(centers)) != len(centers):
        p.error("invalid centers")
    jobs = list(product(centers, a.seeds))
    root = a.out
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        "args": vars(a),
        "data": file_sha256(a.data),
        "config": file_sha256(a.config),
        "code": {
            f.name: file_sha256(f) for f in sorted(Path(__file__).parent.glob("*.py"))
        },
    }
    manifest = json.dumps(fingerprint, default=str, sort_keys=True, indent=2)
    lock = root / "grid.json"
    if lock.exists() and lock.read_text() != manifest:
        p.error("Inputs or code changed; use a new --out")
    lock.write_text(manifest)

    def run(worker):
        device = a.devices[worker]
        paths = []
        for center, seed in jobs[worker :: len(a.devices)]:
            folder = root / f"center{sites.index(center)}_seed{seed}"
            done = folder / "DONE"
            if done.exists():
                paths.append(folder / done.read_text())
                continue
            folder.mkdir(exist_ok=True)
            target = folder / f"run{len(list(folder.glob('run*')))}"
            cmd = [
                sys.executable,
                "-m",
                "rsi_tsc.agent",
                "--world",
                "--world-device",
                "cpu" if device == "cpu" else "cuda",
                "--world-epochs",
                str(a.epochs),
                "--config",
                str(a.config),
                "--data",
                str(a.data),
                "--holdout",
                center,
                "--seed",
                str(seed),
                "--steps",
                str(a.steps),
                "--budget",
                str(a.budget),
                "--rounds",
                str(a.rounds),
                "--out",
                str(target),
            ]
            for key in ("check_only", "dev_only", "shift"):
                if getattr(a, key):
                    cmd.append("--" + key.replace("_", "-"))
            env = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            )
            if device != "cpu":
                env["CUDA_VISIBLE_DEVICES"] = device
            print(device, center, seed, target, flush=True)
            with target.with_suffix(".log").open("w") as log:
                subprocess.run(
                    cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
                )
            done.write_text(target.name)
            paths.append(target)
        return paths

    with ThreadPoolExecutor(len(a.devices)) as pool:
        paths = [
            path for batch in pool.map(run, range(len(a.devices))) for path in batch
        ]
    if not a.check_only:
        summarize(root, paths, a.dev_only)


if __name__ == "__main__":
    main()
