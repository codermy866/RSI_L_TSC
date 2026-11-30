"""Run and report the reproducible synthetic benchmark."""
import argparse
import csv
import json
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter

from .data import file_sha256, make_demo


def write_atomic(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def write_json(path, value):
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=Path, required=True)
    args = parser.parse_args()
    root = Path("research")
    research = root
    if (root / "protocol.json").exists() or any((root / "agent_cycles").glob("search-*")):
        research = root / "synthetic"
        research.mkdir(exist_ok=True)
    data = root / "data/demo.jsonl"
    data.parent.mkdir(parents=True, exist_ok=True)
    if not data.exists():
        make_demo(data)
    with data.open(encoding="utf-8") as source:
        if any(json.loads(line)["data_kind"] != "synthetic" for line in source if line.strip()):
            raise ValueError("The demo input must contain only synthetic data.")
    run = Path("runs") / args.cycle.name
    run.parent.mkdir(exist_ok=True)
    config = Path("configs/pilot.json")
    command = [
        "-m", "rsi_tsc.benchmark", "--data", str(data), "--config", str(config),
        "--out", str(run), "--holdout", "sim-center-1", "--budgets", "4",
        "--seeds", "17", "--rounds", "3", "--bootstrap", "100",
    ]
    reproduction = shlex.join([".venv/bin/python", *command])
    protocol = {
        "data_kind": "synthetic",
        "dataset_sha256": file_sha256(data),
        "config_sha256": file_sha256(config),
        "holdout": "sim-center-1",
        "seed": 17,
        "budget": 4,
        "rounds": 3,
        "bootstrap": 100,
        "threshold": "maximize source-development sensitivity at specificity >= 0.75",
        "primary_metric": "CIN2+ sensitivity",
        "selection": "mechanism verification only",
    }
    write_json(args.cycle / "protocol.json", protocol)
    start = perf_counter()
    result = subprocess.run([sys.executable, *command])
    version = {str(path): file_sha256(path) for path in sorted(Path("rsi_tsc").glob("*.py"))}
    trial = {
        **protocol,
        "hypothesis": "RSI one-step replay supplies preference for a legal acquisition over STOP.",
        "source_sha256": version,
        "command": reproduction,
        "run": str(run),
        "seconds": perf_counter() - start,
        "exit_code": result.returncode,
        "conclusion": "failed",
    }
    if result.returncode == 0:
        budget = run / "budget_04"
        manifest = json.loads((budget / "run.json").read_text(encoding="utf-8"))
        if manifest["status"] == "complete" and manifest["dataset_sha256"] == protocol["dataset_sha256"]:
            trial["conclusion"] = "inconclusive"
            trial["reason"] = "Synthetic run, with no retrospective cohort for selection."
            trial["metrics"] = read_rows(run / "benchmark_summary.csv")
            trial["paired_metrics"] = read_rows(run / "paired_differences_by_budget.csv")
    with (research / "trials.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps(trial, ensure_ascii=False) + "\n")
    if trial["conclusion"] == "failed":
        raise RuntimeError(f"Benchmark failed. See {args.cycle}.")
    write_atomic(research / "results.csv", (budget / "scores_by_center.csv").read_text(encoding="utf-8"))
    candidate = "ppo_recoverable_preference"
    rounds = [row for row in read_rows(budget / "training_rounds.csv") if row["method"] == candidate]
    cohort = next(row for row in read_rows(run / "cohort_audit.csv") if row["center"] == protocol["holdout"])
    lines = [
        "# RSI_L_TSC 模拟验证", "",
        f"数据类型为 `synthetic`。留出 {protocol['holdout']}，{cohort['patients']} 例，"
        f"其中 CIN2+ {cohort['cin2_plus']} 例。种子 {protocol['seed']}，预算 {protocol['budget']}。", "",
        "| 方法 | 敏感度 | 特异度 | 平均调用 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in trial["metrics"]:
        lines.append(f'| `{row["method"]}` | {float(row["mean_center_sensitivity"]):.2%} | '
                     f'{float(row["mean_center_specificity"]):.2%} | '
                     f'{float(row["mean_calls_per_patient"]):.3f} |')
    lines.extend(["", "## 同病例配对差与 95% CI", "",
                  "| 参照 | 指标 | 差值 | 95% CI |", "| --- | --- | ---: | --- |"])
    for row in trial["paired_metrics"]:
        if row["method"] == candidate:
            lines.append(f'| `{row["reference"]}` | {row["metric"]} | {float(row["difference"]):+.4f} | '
                         f'[{float(row["ci_low"]):+.4f}, {float(row["ci_high"]):+.4f}] |')
    lines.extend(["", "## 偏好更新", "",
                  "| 轮次 | 样本数 | 额外梯度步 | 更新前平均对数赔率 | 更新后平均对数赔率 |",
                  "| ---: | ---: | ---: | ---: | ---: |"])
    for row in rounds:
        lines.append(f'| {row["round"]} | {row["preference_samples"]} | {row["preference_gradient_steps"]} | '
                     f'{row["preference_log_odds_before"] or "—"} | {row["preference_log_odds_after"] or "—"} |')
    lines.extend(["", f"原始输出位于 `{run}`。复跑时改用新的 `--out` 路径。", "",
                  f"`{reproduction}`", "",
                  "状态为 `needs_data`。真实数据选优和独立外部验证待提供合规的队列特征。", ""])
    write_atomic(research / "results_summary.md", "\n".join(lines))
    write_json(args.cycle / "status.json", {
        "status": "needs_data", "summary": "模拟对照和首个候选已运行，真实队列待接入。",
        "result_paths": [str(research / name) for name in
                         ("results_summary.md", "results.csv", "trials.jsonl")] + [str(run)],
    })


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


if __name__ == "__main__":
    main()
