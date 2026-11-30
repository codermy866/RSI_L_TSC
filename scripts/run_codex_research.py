"""Run one Codex session per research cycle and keep its outputs for resuming."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


STATUSES = {
    "synthetic": {"needs_data"},
    "search": {"continue", "search_complete", "needs_data", "blocked"},
    "final": {"final_complete", "needs_data", "blocked"},
}


def read_status(path, phase, root):
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or result.get("status") not in STATUSES[phase]:
        raise ValueError("unexpected status for this phase")
    summary = result.get("summary")
    paths = result.get("result_paths")
    if not isinstance(summary, str) or not summary.strip() or not isinstance(paths, list):
        raise ValueError("status must contain a summary and a result_paths array")
    for item in paths:
        if not isinstance(item, str):
            raise ValueError("result paths must be strings")
        result_path = (root / item).resolve()
        if not result_path.is_relative_to(root) or not result_path.exists():
            raise ValueError(f"missing or out-of-project result path: {item}")
    if result["status"] == "search_complete" and not (root / "research/frozen_trial.json").is_file():
        raise ValueError("search_complete requires research/frozen_trial.json")
    if result["status"] == "final_complete" and not (root / "research/results_summary.md").is_file():
        raise ValueError("final_complete requires research/results_summary.md")
    return result


def terminate(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_cycle(command, root, cycle, prompt, env, phase, remaining_seconds):
    status_path = cycle / "status.json"
    footer = (
        f"\n\n## 本次启动参数\n"
        f"本轮目录为 `{cycle}`，阶段为 `{phase}`。"
        f"在本轮完成后按第 6 节把状态 JSON 写到 `{status_path}`。"
        f"当前最多还有约 {int(remaining_seconds / 60)} 分钟。"
        "先续跑已登记的未完成试验，再做本阶段的工作。"
    )
    if phase == "synthetic":
        command = [sys.executable, "-m", "rsi_tsc.smoke", "--cycle", str(cycle)]
        message = None
    else:
        command = [*command, "--output-last-message", str(cycle / "last_message.md"), "-"]
        message = prompt + footer
    log_name = "stdout.log" if phase == "synthetic" else "events.jsonl"
    with (cycle / log_name).open("w", encoding="utf-8") as events, (
        cycle / "stderr.log"
    ).open("w", encoding="utf-8") as errors:
        process = subprocess.Popen(
            command,
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=events,
            stderr=errors,
            text=True,
            encoding="utf-8",
            start_new_session=True,
        )
        try:
            process.communicate(message, timeout=remaining_seconds)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            terminate(process)
            raise
    if process.returncode:
        raise RuntimeError(f"Research subprocess exited with {process.returncode}. See {cycle / 'stderr.log'}")
    return read_status(status_path, phase, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cycles", type=int, default=12)
    parser.add_argument("--hours", type=float, default=12)
    parser.add_argument("--phase", choices=("search", "final"), default="search")
    parser.add_argument("--offline", action="store_true", help="Omit live web search.")
    args = parser.parse_args()
    if args.max_cycles < 1 or not math.isfinite(args.hours) or args.hours <= 0:
        parser.error("--max-cycles and --hours must be positive.")
    root = Path(__file__).resolve().parents[1]
    research = root / "research"
    cycles = research / "agent_cycles"
    cycles.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.hours * 3600
    env = os.environ.copy()
    if args.phase == "search":
        env.pop("RSI_FINAL_DATA", None)
    phase = "synthetic" if args.phase == "search" and not env.get("RSI_DEV_DATA") else args.phase
    base_command, prompt = [], ""
    if phase != "synthetic":
        codex = shutil.which("codex")
        if codex is None:
            parser.error("Codex CLI was not found on PATH.")
        prompt = (root / "RSI_L_TSC_Codex_Prompt.md").read_text(encoding="utf-8")
        base_command = [codex]
        if not args.offline and phase == "search":
            base_command.append("--search")
        base_command += ["exec", "--sandbox", "workspace-write", "--skip-git-repo-check", "--json"]

    with (cycles / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another research launcher is running in this project.")
        if phase == "final" and not (research / "frozen_trial.json").is_file():
            parser.error("Final evaluation requires research/frozen_trial.json.")

        previous = sorted(
            ((int(path.name.removeprefix(f"{phase}-")), path) for path in cycles.glob(f"{phase}-*")
             if path.is_dir() and path.name.removeprefix(f"{phase}-").isdigit()),
            key=lambda item: item[0],
        )
        if previous:
            try:
                status = read_status(previous[-1][1] / "status.json", phase, root)["status"]
            except (OSError, ValueError, TypeError):
                status = None
            if status in {"search_complete", "final_complete"}:
                print(f"{status}: {previous[-1][1]}", flush=True)
                return 0

        next_number = previous[-1][0] + 1 if previous else 1
        limit = args.max_cycles if phase == "search" else 1
        for number in range(next_number, next_number + limit):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            cycle = cycles / f"{phase}-{number:04d}"
            cycle.mkdir()
            print(f"Running {cycle.relative_to(root)}", flush=True)
            try:
                result = run_cycle(base_command, root, cycle, prompt, env, phase, remaining)
            except subprocess.TimeoutExpired:
                print(f"Time window ended. Resume with the same command. Logs: {cycle}", file=sys.stderr)
                return 124
            except KeyboardInterrupt:
                print(f"Interrupted. Resume with the same command. Logs: {cycle}", file=sys.stderr)
                return 130
            except (OSError, ValueError, TypeError, RuntimeError) as error:
                print(f"Cycle did not complete: {error}\nLogs: {cycle}", file=sys.stderr)
                return 1
            status = result["status"]
            print(f"{status}: {result['summary']}", flush=True)
            for path in result["result_paths"]:
                print(path, flush=True)
            if status != "continue":
                if phase == "synthetic":
                    return 0
                return 2 if status in {"needs_data", "blocked"} else 0

    print("Research window ended. Resume with the same command.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
