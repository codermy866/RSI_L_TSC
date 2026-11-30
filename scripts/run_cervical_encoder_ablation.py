"""Run the paired point-level OCT encoder comparison with archived splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from rsi_tsc.data import file_sha256
from scripts.run_real_cohorts import dump, read_jsonl

DATA = Path("research/data/real")
FEATURES = DATA / "encoder_ablation"
RESULTS = Path("research/encoder_ablation")
PREVIOUS = Path("research/retrospective/pathology")
RUNS = Path("runs/encoder_ablation")
ARMS = ("convnext224", "dinov2", "clip")
MODES = ("oct_text", "oct_colpo_text")
METHODS = ("fixed_order", "ppo_uniform", "ppo_recoverable", "all_evidence")


def validate_pairs(source, replacement):
    base, changed = read_jsonl(source), read_jsonl(replacement)
    if len(base) != len(changed):
        raise ValueError("Changed cohort size.")
    n_oct = 0
    for old, new in zip(base, changed):
        if ({k: v for k, v in old.items() if k != "evidence"}
                != {k: v for k, v in new.items() if k != "evidence"}):
            raise ValueError("Changed case metadata or ordering.")
        a, b = old["evidence"], new["evidence"]
        if a.keys() != b.keys():
            raise ValueError("Changed evidence availability.")
        for slot, vector in a.items():
            if slot.startswith("oct_"):
                if len(b[slot]) != 32:
                    raise ValueError("Changed OCT feature dimension.")
                n_oct += 1
            elif b[slot] != vector:
                raise ValueError("Changed a non-OCT evidence vector.")
    return n_oct


def get_jobs(arm, phase):
    directory = RESULTS / arm
    directory.mkdir(parents=True, exist_ok=True)
    digests = {}
    for mode in MODES:
        filename = f"{phase}_{mode}.jsonl"
        original, data = DATA / "pathology" / filename, FEATURES / arm / filename
        n_oct = validate_pairs(original, data)
        digests[mode] = (str(data), file_sha256(data), file_sha256(original), n_oct)
    jobs = []
    for original in read_manifest(PREVIOUS / f"{phase}_jobs.json"):
        old = Path(original["run"])
        if "_b4_" not in old.name:
            continue
        mode = old.parent.name
        baseline = read_manifest(old / "run.json")
        data_path, digest, archived_digest, n_oct = digests[mode]
        if baseline["status"] != "complete" or baseline["dataset_sha256"] != archived_digest:
            raise ValueError(f"Historical split did not match the original features at {old}.")
        out = RUNS / arm / phase / mode / old.name
        command = shlex.split(original["command"])
        command[0] = sys.executable
        command[command.index("--data") + 1] = data_path
        command[command.index("--out") + 1] = str(out)
        command[command.index("--bootstrap") + 1] = "100"
        command.extend(["--methods", *METHODS])
        jobs.append({"run": str(out), "old_run": str(old), "mode": mode,
                     "data_sha256": digest, "oct_slots": n_oct, "command": command})
    if len(jobs) != (18 if phase == "development" else 6):
        raise ValueError("Incomplete set of previous folds.")
    return jobs


def read_manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def execute(job):
    path, old = Path(job["run"]), Path(job["old_run"])
    manifest = path / "run.json"
    if path.exists() and (not manifest.is_file() or read_manifest(manifest)["status"] != "complete"):
        number = 1
        while path.with_name(f"{path.name}.failed-{number}").exists():
            number += 1
        path.rename(path.with_name(f"{path.name}.failed-{number}"))
    if not manifest.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".log").open("a", encoding="utf-8") as log:
            result = subprocess.run(job["command"], stdout=log, stderr=subprocess.STDOUT)
            log.write(f"exit={result.returncode}\n")
            if result.returncode:
                raise RuntimeError(f"Run failed. See {path.with_suffix('.log')}.")
    finished = read_manifest(manifest)
    if (finished["status"] != "complete" or finished["dataset_sha256"] != job["data_sha256"]
            or finished["budget"] != 4 or set(finished["methods"]) != set(METHODS)):
        raise ValueError(f"Mismatched run {path}.")
    if (path / "fold_01/split.json").read_bytes() != (old / "fold_01/split.json").read_bytes():
        raise ValueError(f"Changed train, calibration or held-out split at {path}.")
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", required=True, choices=ARMS)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    os.umask(0o077)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for phase in ("development", "external"):
            jobs = []
            for arm in args.arms:
                if not (FEATURES / arm / "features.json").is_file():
                    raise ValueError(f"Feature export is incomplete for {arm}.")
                pairs = get_jobs(arm, phase)
                dump(RESULTS / arm / f"{phase}_jobs.json", pairs)
                jobs.extend(pairs)
            if phase == "development":
                pilots = [job for job in jobs
                          if job["mode"] == "oct_colpo_text" and Path(job["run"]).name == "enshi_b4_s17"]
                for done in pool.map(execute, pilots):
                    print(f"pilot complete {done}", flush=True)
                jobs = [job for job in jobs if job not in pilots]
            for done in pool.map(execute, jobs):
                print(f"complete {done}", flush=True)
            for arm in args.arms:
                manifest = RESULTS / arm / f"{phase}_jobs.json"
                dump(RESULTS / arm / f"{phase}_status.json",
                     {"status": "complete", "folds": len(read_manifest(manifest))})


if __name__ == "__main__":
    main()
