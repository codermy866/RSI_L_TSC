"""One predeclared LOCO fold per invocation. See AGENT.md."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .benchmark_policies import fit_grouped_dime, fit_random
from .data import file_sha256, load_cohort, load_settings, make_demo, make_split
from .improver import POOL, evolve
from .replay import CaseReplay, fit_greedy, fit_reader, fixed_candidates, run_case
from .report import metrics, select_threshold, write_csv
from .solver import Solver, execute, fit_values


def partition(c, center, seed, cfg):
    source, cal, test = make_split(c, center, seed, cfg["development_fraction"])

    def split(ids, frac):
        return train_test_split(
            ids, test_size=frac, random_state=seed, stratify=c.labels[ids]
        )

    train, other = split(source, 0.45)
    discover, other = split(other, 2 / 3)
    verify, confirm = split(other, 0.5)
    parts = {
        "train": train,
        "discover": discover,
        "verify": verify,
        "confirm": confirm,
        "cal": cal,
        "test": test,
    }
    for name, ids in parts.items():
        if name != "test" and len(np.unique(c.labels[ids])) < 2:
            raise ValueError(f"Insufficient class support for {name}")
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--data", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--holdout")
    parser.add_argument("--config", type=Path, default=Path("configs/agent6.json"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--penalty", type=float, default=0.25)
    parser.add_argument(
        "--local-lm",
        type=Path,
        help="Optional local causal LM with q_proj/v_proj and PEFT",
    )
    parser.add_argument("--shift", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    cfg = load_settings(args.config)
    n = cfg["ppo_rollout_steps"]
    if (
        min(args.steps, args.budget) < 1
        or args.steps % n
        or args.rounds < 0
        or not 1 <= args.top_k < len(POOL)
        or not 0 <= args.penalty < np.inf
    ):
        parser.error(
            "Use positive rollout multiples, positive budget, nonnegative rounds/penalty and valid top-k"
        )
    if not args.demo and not args.holdout:
        parser.error("--holdout required for real data")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    if args.demo:
        args.data = out / "demo.jsonl"
        make_demo(args.data)
        args.holdout = args.holdout or "sim-center-1"
    c = load_cohort(args.data, cfg)
    parts = partition(c, args.holdout, args.seed, cfg)
    info = {
        "args": vars(args),
        "config": cfg,
        "sha256": file_sha256(args.data),
        "kind": c.kind,
        "slots": c.slots,
        "pool": [asdict(r) for r in POOL],
        "partitions": {k: v.tolist() for k, v in parts.items()},
    }
    (out / "protocol.json").write_text(json.dumps(info, default=str, indent=2))
    print(c.kind, {k: len(v) for k, v in parts.items()}, flush=True)
    if args.check_only:
        return
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        experiment(args, cfg, c, **parts)


def experiment(args, cfg, c, train, discover, verify, confirm, cal, test):
    out, seed, b = args.out, args.seed, args.budget
    reader = fit_reader(c, train, max(6, b), cfg["masks_per_case"], seed)
    joblib.dump(reader, out / "reader.joblib")
    env = CaseReplay(c, reader, train, b, cfg)
    n = cfg["ppo_rollout_steps"]
    model = MaskablePPO(
        "MlpPolicy",
        env,
        device="cpu",
        seed=seed,
        gamma=1.0,
        n_steps=n,
        batch_size=n // 2,
        n_epochs=4,
    )
    model.learn(total_timesteps=args.steps)
    model.save(out / "base")
    one = fit_values(env, train, seed)
    two = fit_values(env, train, seed, one)
    torch.save([one.state_dict(), two.state_dict()], out / "values.pt")
    base = Solver(model, two)
    arms = {
        "ppo": (Solver(model), None, False),
        "one": (Solver(model, one), None, False),
        "two": (base, None, False),
        "force": (base, None, True),
    }
    history = {}
    for name, learn, update in [
        ("fixed", False, True),
        ("improver", True, False),
        ("joint", True, True),
    ]:
        if not args.rounds:
            break
        solver = Solver(MaskablePPO.load(out / "base.zip", device="cpu"), two)
        lm = None
        if args.local_lm:
            from .rule_lm import RuleLM

            torch.manual_seed(seed)
            lm = RuleLM(args.local_lm)
        history[name] = []
        for rule, log in evolve(
            env,
            solver,
            discover,
            verify,
            confirm,
            args.rounds,
            args.top_k,
            args.penalty,
            learn,
            update,
            cfg["minimum_net_gain"],
            lm,
        ):
            history[name].append(log)
            tag = name + str(log["round"])
            solver.model.save(out / tag)
            if lm is not None and learn:
                lm.net.save_pretrained(out / (tag + "_lora"))
            arms[tag] = (
                Solver(MaskablePPO.load(out / (tag + ".zip"), device="cpu"), two),
                rule,
                False,
            )
            if name == "joint":
                arms["frozen_solver" + str(log["round"])] = (base, rule, False)
        del lm
    (out / "evolution.json").write_text(json.dumps(history, indent=2))
    policies = {
        "random": fit_random(c, seed),
        "greedy": fit_greedy(c, reader, train, b, cfg, seed),
        "dime": fit_grouped_dime(c, reader, train, b, cfg, seed),
    }

    def utility(policy):
        from .replay import probability_loss

        return np.mean(
            [
                -float(
                    probability_loss(
                        c.labels[i], episode.probability, env.positive_weight
                    )
                )
                - env.call_cost * len(episode.actions)
                for i in discover
                for episode in [run_case(env, i, policy)]
            ]
        )

    policies["fixed_order"] = max(fixed_candidates(c), key=utility)

    def adapt(policy):
        def choose(e, obs):
            logits = np.full(e.stop + 1, -np.inf)
            logits[policy(e, obs)] = 0.0
            return logits

        return choose

    arms.update({k: (adapt(v), None, False) for k, v in policies.items()})
    p = [execute(env, i, base)[0]["probability"] for i in cal]
    threshold = select_threshold(c.labels[cal], p, cfg["specificity_target"])
    scenarios = [("original", c, b)]
    if args.shift:
        available = c.available.copy()
        available[:, c.groups[1]] = False
        scenarios.append(("no_colpo", replace(c, available=available), b))
        scenarios.extend(("budget" + str(v), c, v) for v in (2, 6) if v != b)
    summary = []
    with (out / "traces.jsonl").open("w") as stream:
        for scenario, cohort, budget in scenarios:
            target = CaseReplay(cohort, reader, test, budget, cfg)
            for method, (solver, rule, force) in arms.items():
                rows = []
                for i in test:
                    row, _ = execute(target, i, solver, rule, force, True)
                    row.update(
                        patient_id=str(c.ids[i]),
                        cin2_plus=int(c.labels[i]),
                        prediction=int(row["probability"] >= threshold),
                        threshold=threshold,
                        method=method,
                        scenario=scenario,
                        center=args.holdout,
                        seed=seed,
                        kind=c.kind,
                    )
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    rows.append(row)
                summary.append(
                    dict(
                        kind=c.kind,
                        center=args.holdout,
                        seed=seed,
                        scenario=scenario,
                        budget=budget,
                        method=method,
                        threshold=threshold,
                        early_stop=np.mean([r["reason"] == "stop" for r in rows]),
                        **metrics(rows),
                    )
                )
    write_csv(out / "summary.csv", summary)


if __name__ == "__main__":
    main()
