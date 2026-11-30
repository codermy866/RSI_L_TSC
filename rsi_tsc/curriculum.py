"""Use training-only early-stop failures to change the next round's case mix."""
import numpy as np

from .replay import probability_loss, run_case


def inspect_failures(env, patients, policy, threshold, cfg, seed, *, preferences=None):
    rng = np.random.default_rng(seed)
    errors, gains, logs = np.zeros(len(patients)), np.zeros(len(patients)), []
    for i, patient in enumerate(patients):
        stop_state = []

        def capture(observation, mask, remaining):
            stop_state.extend((observation, mask, remaining))

        case = run_case(env, patient, policy, on_stop=capture if preferences is not None else None)
        unused = np.flatnonzero(env.cohort.available[patient] & ~case.seen)
        eligible = (env.cohort.labels[patient] == 1 and case.probability < threshold
                    and case.stopped and len(case.actions) < env.budget and unused.size > 0)
        # Keep candidate ordering independent of the classifier's hidden evidence values.
        ordered = rng.permutation(len(env.cohort.slots))
        if eligible:
            candidates = ordered[np.isin(ordered, unused)][:cfg["max_probe_branches"]]
            alternatives = np.repeat(case.seen[None, :], len(candidates), axis=0)
            alternatives[np.arange(len(candidates)), candidates] = True
            new_prob = env.predict(patient, alternatives)
            before = probability_loss(1, case.probability, env.positive_weight)
            better = before - probability_loss(1, new_prob, env.positive_weight) - env.call_cost
            best = int(np.argmax(better))
            errors[i] = 1
            gains[i] = float(better[best]) if better[best] > cfg["minimum_net_gain"] else 0
            logs.append({
                "patient_id": str(env.cohort.ids[patient]),
                "original_probability": case.probability,
                "observed_actions": [env.cohort.slots[a] for a in case.actions],
                "candidate_calls": len(candidates),
                "best_probe": env.cohort.slots[candidates[best]],
                "best_probability": float(new_prob[best]),
                "best_net_gain": float(better[best]),
                "recovered_at_threshold": bool(new_prob[best] >= threshold),
                "prioritized": bool(gains[i]),
            })
            if preferences is not None and gains[i] > 0:
                observation, mask, remaining = stop_state
                action = int(candidates[best])
                if remaining <= 0 or action == env.stop or not (mask[action] and mask[env.stop]):
                    raise ValueError("Preference must compare two legal actions at a pre-STOP state.")
                preferences.append((observation, mask, action, gains[i]))
                logs[-1].update({
                    "remaining_budget": remaining,
                    "pre_stop_observation": observation.tolist(),
                    "pre_stop_action_mask": mask.tolist(),
                })
    return errors, gains, logs


def mix_weights(scores, fraction, max_multiplier):
    """Retain routine training examples and cap any single example's share."""
    count = len(scores)
    if not np.any(scores > 0):
        return np.full(count, 1 / count)
    weights = (1 - fraction) / count + fraction * scores / scores.sum()
    cap = max_multiplier / count
    capped = weights > cap
    while capped.any():
        excess = (weights[capped] - cap).sum()
        weights[capped] = cap
        room = np.maximum(cap - weights, 0)
        if room.sum() <= 0:
            break
        weights += excess * room / room.sum()
        capped = weights > cap + 1e-12
    return weights / weights.sum()
