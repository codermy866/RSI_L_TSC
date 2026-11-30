"""Execute the locked retrospective grid and retain each fold's outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter

DATA = Path(os.environ.get("RSI_RETRO_DATA_DIR", "research/data/real"))
RESULTS = Path(os.environ.get("RSI_RETRO_RESULTS_DIR", "research/retrospective"))
RUNS = Path(os.environ.get("RSI_RETRO_RUN_DIR", "runs/retrospective"))
CONFIG = Path("configs/pilot.json")
BUDGETS = (2, 4, 6)
SEEDS = (17, 29, 43)
MODES = ("oct_text", "oct_colpo_text")
DEV_CENTERS = ("enshi", "wuda", "xiangyang")


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def cohort(mode, phase, development, *, include_additional_centers):
    rows = development[:]
    centers = list(DEV_CENTERS)
    if phase == "external":
        targets = read_jsonl(DATA / "five-external.jsonl")
        if mode == "oct_text" and include_additional_centers:
            targets += read_jsonl(DATA / "outside.jsonl")
        centers = sorted({row["center"] for row in targets})
        if set(centers) & set(DEV_CENTERS):
            raise ValueError("The source and external center sets overlap.")
        rows.extend(targets)
    ids = [row["patient_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("The cohort contains repeated patient IDs.")
    path = DATA / f"{phase}_{mode}.jsonl"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for record in rows:
            if mode == "oct_text":
                record = {**record, "evidence": {slot: value for slot, value in record["evidence"].items()
                                                 if not slot.startswith("colpo_")}}
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
    temporary.replace(path)
    return path, centers


def execute(job, env):
    path, command, data_hash = job
    manifest = path / "run.json"
    if manifest.is_file():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if existing["status"] == "complete" and existing["dataset_sha256"] == data_hash:
            return path, 0
    if path.exists():
        attempt = 1
        while path.with_name(f"{path.name}.failed-{attempt}").exists():
            attempt += 1
        path.rename(path.with_name(f"{path.name}.failed-{attempt}"))
    log = path.with_suffix(".log")
    started = perf_counter()
    with log.open("a", encoding="utf-8") as output:
        output.write(shlex.join(command) + "\n")
        output.flush()
        run = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, env=env)
        output.write(f"exit={run.returncode} wall_seconds={perf_counter() - started:.3f}\n")
    return path, run.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("development", "external"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    os.umask(0o077)
    phase = args.phase
    RESULTS.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((RESULTS / "protocol.json").read_text(encoding="utf-8"))
    development_file = DATA / "development.jsonl"
    config_hash = digest(CONFIG)
    source_hash = digest(development_file)
    code_hashes = {str(path): digest(path) for path in sorted(Path("rsi_tsc").glob("*.py"))}
    grouped = bool(protocol.get("grouping"))
    if grouped:
        worker_file = Path("scripts/run_grouped_cervical.py")
        code_hashes[str(worker_file)] = digest(worker_file)
    if config_hash != protocol["config_sha256"]:
        parser.error("The benchmark configuration differs from the locked protocol.")
    if phase == "external":
        frozen = json.loads((RESULTS / "frozen_trial.json").read_text(encoding="utf-8"))
        if (frozen["development_sha256"], frozen["config_sha256"], frozen["code_sha256"]) != (
                source_hash, config_hash, code_hashes):
            parser.error("Source data, benchmark configuration, or code differs from the frozen trial.")
    development = read_jsonl(development_file)
    if {row["center"] for row in development} != set(DEV_CENTERS):
        parser.error("The development dataset does not match the locked center set.")
    run_root = RUNS / phase
    jobs = []
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    for mode in MODES:
        data, centers = cohort(mode, phase, development,
                               include_additional_centers=protocol.get("additional_external_eval", True))
        data_hash = digest(data)
        base = run_root / mode
        base.mkdir(parents=True, exist_ok=True)
        target_groups = [(center,) for center in centers] if phase == "development" else [tuple(centers)]
        for group, budget, seed in itertools.product(target_groups, BUDGETS, SEEDS):
            path = base / f"{group[0] if phase == 'development' else 'joint'}_b{budget}_s{seed}"
            worker = ["scripts.run_grouped_cervical"] if grouped else ["rsi_tsc.run", "run"]
            command = [sys.executable, "-m", *worker, "--data", str(data), "--config", str(CONFIG),
                       "--out", str(path), "--budget", str(budget), "--reader-budget", str(max(BUDGETS)),
                       "--seed", str(seed)]
            if not grouped:
                command.extend(["--bootstrap", "200"])
            for center in group:
                command.extend(["--holdout", center])
            if phase == "external" and not grouped:
                command.append("--joint-holdout")
            jobs.append((path, command, data_hash))
    dump(RESULTS / f"{phase}_jobs.json", [
        {"run": str(path), "command": shlex.join(command), "data_sha256": data_hash}
        for path, command, data_hash in jobs])
    audit = {"phase": phase, "development_sha256": source_hash, "config_sha256": config_hash,
             "code_sha256": code_hashes, "planned": len(jobs), "completed": 0, "failed": []}
    status = RESULTS / f"{phase}_status.json"
    dump(status, audit)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        pending = {workers.submit(execute, job, env): job for job in jobs}
        for future in as_completed(pending):
            path, code = future.result()
            if code:
                audit["failed"].append({"path": str(path), "exit_code": code})
            else:
                audit["completed"] += 1
            print(f"{'failed' if code else 'complete'} {path}", flush=True)
            dump(status, audit)
    if audit["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
