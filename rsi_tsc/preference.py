"""Supervise the PPO policy at observed, recoverable early-stop states."""
import numpy as np
import torch
from torch.nn import functional


def update_preferences(model, preferences, stop, coefficient):
    stats = {
        "preference_samples": len(preferences),
        "preference_gradient_steps": 0,
        "preference_mean_gain": None,
        "preference_log_odds_before": None,
        "preference_log_odds_after": None,
    }
    if not preferences:
        return stats
    observations, masks, actions, gains = zip(*preferences)
    stats["preference_mean_gain"] = float(np.mean(gains))
    if coefficient == 0:
        return stats

    policy = model.policy
    observation, _ = policy.obs_to_tensor(np.stack(observations))
    masks = np.stack(masks)
    preferred = torch.as_tensor(actions, device=policy.device)
    stopped = torch.full_like(preferred, stop)
    weights = torch.as_tensor(gains, device=policy.device, dtype=torch.float32)

    def log_odds():
        distribution = policy.get_distribution(observation, action_masks=masks)
        return distribution.log_prob(preferred) - distribution.log_prob(stopped)

    odds = log_odds()
    loss = coefficient * (weights * functional.softplus(-odds)).mean()
    policy.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), model.max_grad_norm)
    policy.optimizer.step()
    with torch.no_grad():
        stats.update(
            preference_gradient_steps=1,
            preference_log_odds_before=odds.mean().item(),
            preference_log_odds_after=log_odds().mean().item(),
        )
    return stats
