"""Command-line entry point for the first RSI_L_TSC benchmark."""
import argparse
import json
import os
from time import perf_counter
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .benchmark_policies import fit_grouped_dime, fit_random
from .curriculum import inspect_failures, mix_weights
from .data import file_sha256, load_cohort, load_settings, make_demo, make_split
from .preference import update_preferences
from .replay import CaseReplay, Episode, fit_greedy, fit_reader, fixed_candidates, run_case
from .report import metrics, paired_intervals, select_threshold, write_csv

PREFERENCE_METHOD = "ppo_recoverable_preference"
PPO_METHODS = ("ppo_uniform", "ppo_once", "ppo_errors", "ppo_recoverable", PREFERENCE_METHOD)
METHODS = ("initial_only", "random_order", "fixed_order", "greedy", "dime_grouped",
           *PPO_METHODS, "all_evidence")


def ppo_policy(model):
    def choose(env, observation):
        action, _ = model.predict(observation, deterministic=True, action_masks=env.action_masks())
        return action.item()
    return choose


def evaluate(cohort, reader, train, dev, test, center, seed, args, cfg, out):
    budget = args.budget
    env = CaseReplay(cohort, reader, train, budget, cfg)
    results, scores, round_logs = [], [], []
    with (out / "split.json").open("w", encoding="utf-8") as output:
        json.dump({name: cohort.ids[ix].tolist() for name, ix in
                   (("train", train), ("development", dev), ("test", test))}, output, indent=2)

    def validation(policy):
        return np.array([run_case(env, i, policy).probability for i in dev])

    def store(method, development_scores, episodes):
        threshold = select_threshold(cohort.labels[dev], development_scores, cfg["specificity_target"])
        rows = []
        for ix, episode in zip(test, episodes):
            rows.append({
                "data_kind": cohort.kind, "center": str(cohort.centers[ix]), "seed": seed, "budget": budget,
                "method": method, "patient_id": str(cohort.ids[ix]), "cin2_plus": int(cohort.labels[ix]),
                "probability": episode.probability, "threshold": threshold,
                "prediction": int(episode.probability >= threshold),
                "calls": len(episode.actions), "stopped": int(episode.stopped),
                "clinical_calls": int(episode.seen[cohort.groups[0]].sum()),
                "colposcopy_calls": int(episode.seen[cohort.groups[1]].sum()),
                "oct_calls": int(episode.seen[cohort.groups[2]].sum()),
                "actions": "|".join(cohort.slots[a] for a in episode.actions),
            })
        results.extend(rows)
        by_center = {}
        for row in rows:
            by_center.setdefault(row["center"], []).append(row)
        for test_center, test_rows in by_center.items():
            scores.append({"data_kind": cohort.kind, "center": test_center, "seed": seed,
                           "budget": budget, "method": method, **metrics(test_rows)})

    if "initial_only" in args.methods:
        def initial_only(env, _observation):
            return env.stop
        store("initial_only", validation(initial_only), [run_case(env, i, initial_only) for i in test])

    if "random_order" in args.methods:
        policy = fit_random(cohort, seed)
        store("random_order", validation(policy), [run_case(env, i, policy) for i in test])

    if "fixed_order" in args.methods:
        policies = fixed_candidates(cohort)
        chosen = max(policies, key=lambda policy: roc_auc_score(cohort.labels[dev], validation(policy)))
        store("fixed_order", validation(chosen), [run_case(env, i, chosen) for i in test])

    if "greedy" in args.methods:
        policy = fit_greedy(cohort, reader, train, budget, cfg, seed)
        store("greedy", validation(policy), [run_case(env, i, policy) for i in test])

    if "dime_grouped" in args.methods:
        policy = fit_grouped_dime(cohort, reader, train, budget, cfg, seed)
        store("dime_grouped", validation(policy), [run_case(env, i, policy) for i in test])

    if "all_evidence" in args.methods:
        def full(ix):
            seen = cohort.available[ix]
            return Episode(float(env.predict(ix, seen[None, :])[0]), list(np.flatnonzero(seen)), seen, False)
        store("all_evidence", np.array([full(i).probability for i in dev]), [full(i) for i in test])

    variants = [method for method in PPO_METHODS if method in args.methods]
    if not variants:
        return results, scores, round_logs
    env_for_ppo = CaseReplay(cohort, reader, train, budget, cfg)
    warmup = MaskablePPO("MlpPolicy", env_for_ppo, device="cpu", seed=seed, gamma=1.0,
                         n_steps=cfg["ppo_rollout_steps"], batch_size=cfg["ppo_rollout_steps"] // 2,
                         n_epochs=4, verbose=0)
    warmup.learn(total_timesteps=args.warmup_steps)
    warmup_path = out / "warmup.zip"
    warmup.save(warmup_path)
    feedback_threshold = select_threshold(cohort.labels[dev], validation(ppo_policy(warmup)),
                                          cfg["specificity_target"])

    for method in variants:
        training = CaseReplay(cohort, reader, train, budget, cfg)
        model = MaskablePPO.load(warmup_path, env=training, device="cpu")
        # Each branch starts with the same random streams and optimizer state.
        model.set_random_seed(seed)
        policy = ppo_policy(model)
        method_dir = out / method
        method_dir.mkdir()
        frozen_weights = None
        for round_index in range(1, args.rounds + 1):
            round_start = perf_counter()
            preferences = [] if method == PREFERENCE_METHOD else None
            errors, gains, traces = inspect_failures(env, train, policy, feedback_threshold,
                                                     cfg, seed + 1000 + round_index,
                                                     preferences=preferences)
            if method == "ppo_once" and frozen_weights is None:
                frozen_weights = mix_weights(gains, cfg["review_fraction"], cfg["max_weight_multiplier"])
            if method == "ppo_once":
                weights = frozen_weights
            else:
                signals = {"ppo_uniform": np.zeros_like(gains),
                           "ppo_errors": errors, "ppo_recoverable": gains,
                           PREFERENCE_METHOD: gains}[method]
                weights = mix_weights(signals, cfg["review_fraction"], cfg["max_weight_multiplier"])
            training.weights = weights
            before = model.num_timesteps
            # SB3 resets the observation and env on each round when reset_num_timesteps=True.
            model.learn(total_timesteps=args.round_steps, reset_num_timesteps=True)
            preference_start = perf_counter()
            preference_stats = update_preferences(
                model, preferences or [], training.stop, cfg.get("preference_coefficient", 1.0))
            preference_seconds = perf_counter() - preference_start if preferences else 0.0
            active_scores = validation(policy)
            log = {
                "center": center, "seed": seed, "method": method, "round": round_index,
                "feedback_threshold": feedback_threshold, "inspected_cases": len(train),
                "early_stop_false_negatives": int(errors.sum()),
                "recoverable_by_loss": int((gains > 0).sum()),
                "crossed_threshold": sum(t["recovered_at_threshold"] for t in traces),
                "probe_calls": sum(t["candidate_calls"] for t in traces),
                "ppo_steps": model.num_timesteps, "prior_session_steps": before,
                "round_seconds": perf_counter() - round_start,
                "preference_seconds": preference_seconds,
                **preference_stats,
                "dev_auroc_after_update": float(roc_auc_score(cohort.labels[dev], active_scores)),
            }
            round_logs.append(log)
            with (method_dir / f"round_{round_index:02}.json").open("w", encoding="utf-8") as file:
                json.dump({"summary": log, "traces": traces,
                           "next_training_weights": dict(zip(cohort.ids[train].tolist(), weights.tolist()))},
                          file, ensure_ascii=False, indent=2)
        model.save(method_dir / "final.zip")
        store(method, validation(policy), [run_case(env, i, policy) for i in test])
    return results, scores, round_logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("make-demo", help="Write fully synthetic records.")
    demo.add_argument("--output", required=True, type=Path)
    demo.add_argument("--per-center", default=48, type=int)
    run = sub.add_parser("run", help="Evaluate one or every held-out center.")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    run.add_argument("--holdout", action="append", help="Repeat flag for several centers. Default runs all.")
    run.add_argument("--joint-holdout", action="store_true",
                     help="Train once per seed on the complement of the explicitly listed centers.")
    run.add_argument("--seed", type=int, action="append")
    run.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    run.add_argument("--budget", default=4, type=int)
    run.add_argument("--reader-budget", type=int, help="Mask budget for fitting the shared reader.")
    run.add_argument("--rounds", default=3, type=int)
    run.add_argument("--warmup-steps", default=1024, type=int)
    run.add_argument("--round-steps", default=512, type=int)
    run.add_argument("--bootstrap", default=2000, type=int)
    args = parser.parse_args()
    if args.command == "make-demo":
        if args.per_center < 6:
            parser.error("--per-center must be at least 6")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        make_demo(args.output, per_center=args.per_center)
        print(args.output)
        return
    if min(args.budget, args.rounds, args.warmup_steps, args.round_steps, args.bootstrap) <= 0:
        parser.error("Budgets, PPO steps, bootstrap repeats and rounds must be positive.")
    if args.reader_budget is None:
        args.reader_budget = args.budget
    if args.reader_budget < args.budget:
        parser.error("--reader-budget must be at least --budget.")
    config = load_settings(args.config)
    step_size = config["ppo_rollout_steps"]
    if args.warmup_steps % step_size or args.round_steps % step_size:
        parser.error(f"Both PPO step counts must be divisible by ppo_rollout_steps ({step_size}).")
    cohort = load_cohort(args.data, config)
    centers = sorted(set(cohort.centers))
    targets = list(dict.fromkeys(args.holdout or centers))
    if len(centers) < 2 or set(targets).difference(centers):
        parser.error("At least two centers are required and held-out centers must exist in the data.")
    seeds = list(dict.fromkeys(args.seed or [17]))
    args.methods = tuple(dict.fromkeys(args.methods))
    if args.joint_holdout and (not args.holdout or set(targets) == set(centers)):
        parser.error("--joint-holdout needs explicit target centers and a nonempty source cohort.")
    fold_targets = [tuple(targets)] if args.joint_holdout else [(center,) for center in targets]
    splits = [("+".join(group), seed, make_split(cohort, group, seed, config["development_fraction"]))
              for group in fold_targets for seed in seeds]
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.set_num_threads(1)
    metadata = {"status": "started", "data_kind": cohort.kind, "dataset_sha256": file_sha256(args.data),
                "centers": targets, "joint_holdout": args.joint_holdout,
                "seeds": seeds, "methods": args.methods, "budget": args.budget,
                "reader_budget": args.reader_budget, "rounds": args.rounds,
                "warmup_steps": args.warmup_steps, "round_steps": args.round_steps,
                "bootstrap": args.bootstrap, "config": config,
                "versions": {name: version(name) for name in
                             ["numpy", "scikit-learn", "torch", "stable-baselines3", "sb3-contrib", "gymnasium"]}}
    manifest = args.out / "run.json"
    manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    predictions, scores, logs = [], [], []
    for count, (center, seed, split) in enumerate(splits, 1):
        print(f"[{count}/{len(splits)}] {center}, seed={seed}", flush=True)
        fold = args.out / f"fold_{count:02}"
        fold.mkdir()
        with threadpool_limits(limits=1):
            reader = fit_reader(cohort, split[0], args.reader_budget, config["masks_per_case"], seed)
            joblib.dump(reader, fold / "reader.joblib")
            pred, score, log = evaluate(cohort, reader, *split, center, seed, args, config, fold)
        predictions.extend(pred)
        scores.extend(score)
        logs.extend(log)
    write_csv(args.out / "predictions.csv", predictions)
    write_csv(args.out / "scores_by_center.csv", scores)
    write_csv(args.out / "training_rounds.csv", logs)
    pairs = [("ppo_uniform", "greedy"), ("ppo_uniform", "dime_grouped"),
             ("ppo_recoverable", "dime_grouped"), ("ppo_recoverable", "ppo_uniform"),
             ("ppo_recoverable", "ppo_once"), ("ppo_recoverable", "ppo_errors"),
             ("ppo_uniform", "fixed_order")]
    pairs.extend((PREFERENCE_METHOD, method) for method in PPO_METHODS if method != PREFERENCE_METHOD)
    pairs = [pair for pair in pairs if all(method in args.methods for method in pair)]
    intervals = paired_intervals(predictions, pairs, args.bootstrap)
    write_csv(args.out / "paired_differences.csv", intervals)
    metadata["status"] = "complete"
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, manifest)
    print(f"Complete: {args.out} ({cohort.kind})", flush=True)


if __name__ == "__main__":
    main()
