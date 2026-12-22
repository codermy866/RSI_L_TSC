"""Action-conditional world model in frozen reader coordinates."""

import numpy as np
import torch
from scipy.special import logit
from torch import nn


def risk_logit(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def transitions(env, ids, seed, repeats):
    """For each sampled prefix evaluate every legal branch with the real frozen reader."""
    rng = np.random.default_rng(seed)
    c = env.cohort
    for i in ids:
        actions = np.flatnonzero(c.available[i])
        if not len(actions):
            continue
        masks = np.eye(env.stop, dtype=bool)[actions]
        empty = risk_logit(env.predict(i, np.zeros((1, env.stop), bool))[0])
        marginal = np.zeros(env.stop)
        marginal[actions] = risk_logit(env.predict(i, masks)) - empty
        for j in range(repeats):
            seen = np.zeros(env.stop, bool)
            seen[
                rng.choice(actions, j % min(env.budget, len(actions)), replace=False)
            ] = True
            legal = c.available[i] & ~seen
            before = risk_logit(env.predict(i, seen[None])[0])
            state = np.r_[c.initial[i], c.available[i], seen, marginal * seen, before]
            after = env.predict(i, seen | np.eye(env.stop, dtype=bool)[legal])
            target = np.zeros((env.stop, 2))
            target[legal, 0] = risk_logit(after) - before
            target[legal, 1] = marginal[legal]
            yield state, legal, target


class Dynamics(nn.Module):
    """Bivariate Gaussian over joint logit change and isolated action contribution."""

    def __init__(self, width, n):
        super().__init__()
        self.n = n
        self.net = nn.Sequential(
            nn.Linear(width, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, n * 5),
        )

    def forward(self, x):
        p = self.net(x).reshape(-1, self.n, 5)
        return p[..., :2], p[..., 2:4].clamp(-4, 3).exp(), 0.95 * p[..., 4].tanh()


def nll(y, mu, sd, rho):
    z = (y - mu) / sd
    d = 1 - rho.square()
    return (
        sd.log().sum(-1)
        + 0.5 * d.log()
        + 0.5 * (z.square().sum(-1) - 2 * rho * z[..., 0] * z[..., 1]) / d
        + np.log(2 * np.pi)
    )


def dataset(env, ids, seed, repeats, device):
    rows = list(transitions(env, ids, seed, repeats))
    if not rows:
        raise ValueError("No observed services for world model")
    x, mask, y = map(np.stack, zip(*rows))
    return (
        torch.tensor(x, dtype=torch.float32, device=device),
        torch.tensor(mask, device=device),
        torch.tensor(y, dtype=torch.float32, device=device),
    )


def fit_world(env, train, discover, seed, device, epochs, repeats):
    torch.manual_seed(seed)
    x, m, y = dataset(env, train, seed, repeats, device)
    net = Dynamics(x.shape[1], env.stop).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    history = []
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(x), device=device).split(128):
            errors = nll(y[idx], *net(x[idx]))[m[idx]]
            loss = errors.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += errors.detach().sum().item()
        history.append(total / m.sum().item())
    net.eval()
    with torch.no_grad():
        a, b, t = dataset(env, discover, seed + 1, min(4, repeats), device)
        supported = m.any(0)
        b = b & supported
        if not b.any():
            raise ValueError("No supported development transitions")
        mu, sd, rho = net(a)
        residual = t[..., 0] - mu[..., 0]
        # Shrink empirical residual variance towards the uncalibrated model.
        scale = (((residual / sd[..., 0]).square() * b).sum(0) + 32) / (b.sum(0) + 32)
        scale = scale.sqrt().clamp(0.25, 4)
        mu0 = (y * m[..., None]).sum(0) / m.sum(0).clamp_min(1)[:, None]
        info = {
            "train_nll": history,
            "discovery_nll": nll(t, mu, sd, rho)[b].mean().item(),
            "discovery_rmse": residual[b].square().mean().sqrt().item(),
            "slot_mean_rmse": (t[..., 0] - mu0[:, 0])[b].square().mean().sqrt().item(),
            "coverage90": ((residual.abs() / sd[..., 0])[b] < 1.645)
            .float()
            .mean()
            .item(),
            "support": m.sum(0).tolist(),
            "scale": scale.tolist(),
        }
    if not np.isfinite(history + [info["discovery_nll"]]).all():
        raise ValueError("Nonfinite dynamics loss")
    return net, scale, supported, info


def entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -p * p.log() - (1 - p) * torch.log1p(-p)


class Planner:
    """One or two service reads; STOP has zero incremental value."""

    def __init__(self, net, scale, supported, horizon, seed, draws):
        self.net, self.scale, self.supported, self.horizon = (
            net,
            scale,
            supported,
            horizon,
        )
        self.device = scale.device
        # Shared deterministic quadrature across actions and policies.
        u = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(draws)
        self.eps = torch.special.ndtri(u.clamp(1e-5, 1 - 1e-5)).to(self.device)
        self.last = None

    def imagine(self, x):
        mu, sd, rho = self.net(x)
        z, w = self.eps.T
        delta = mu[..., 0, None] + sd[..., 0, None] * self.scale[:, None] * z
        isolated = mu[..., 1, None] + sd[..., 1, None] * (
            rho[..., None] * z + (1 - rho.square()).sqrt()[..., None] * w
        )
        p = (x[:, None, -1:] + delta).sigmoid()
        # Jensen gap under the predicted marginal, not entropy of an uncalibrated prior.
        gain = entropy(p.mean(-1)) - entropy(p).mean(-1)
        return gain, delta, isolated, p

    @torch.no_grad()
    def __call__(self, env, obs):
        i, n = env.patient, env.stop
        # Immutable replay archives allow identical branches to share forecasts.
        cache = vars(env).setdefault("_world_cache", {})
        key = (
            self.net,
            self.scale,
            self.eps,
            self.horizon,
            i,
            env.seen.tobytes(),
            env.cohort.available[i].tobytes(),
            env.budget - env.calls,
            env.call_cost,
            env.probability,
        )
        if key in cache:
            scores, self.last = cache[key]
            return scores.copy()
        marginal = np.zeros(n)
        if env.seen.any():
            masks = np.eye(n, dtype=bool)[env.seen]
            base = env.predict(i, np.zeros((1, n), bool))[0]
            marginal[env.seen] = risk_logit(env.predict(i, masks)) - risk_logit(base)
        state = np.r_[
            env.cohort.initial[i],
            env.cohort.available[i],
            env.seen,
            marginal,
            risk_logit(env.probability),
        ]
        x = torch.tensor(state, device=self.device, dtype=torch.float32)[None]
        legal = (
            torch.as_tensor(env.action_masks()[:-1], device=self.device)
            & self.supported
        )
        gain, d, v, p = self.imagine(x)
        q = gain[0] - env.call_cost
        if self.horizon == 2 and env.budget - env.calls >= 2:
            k = len(self.eps)
            imagined = x.expand(n * k, -1).clone()
            a = torch.arange(n, device=self.device).repeat_interleave(k)
            row = torch.arange(n * k, device=self.device)
            imagined[row, a - 2 * n - 1] = 1
            imagined[row, a - n - 1] = v.flatten()
            imagined[:, -1] += d.flatten()
            future = self.imagine(imagined)[0] - env.call_cost
            future[:, ~legal] = -torch.inf
            future[row, a] = -torch.inf
            q += future.amax(1).clamp_min(0).view(n, k).mean(1)
        self.last = (
            torch.stack(
                [
                    p.mean(-1)[0],
                    gain[0],
                    q,
                    d[0].mean(-1) + x[0, -1],
                    d[0].std(-1, unbiased=False),
                ]
            )
            .cpu()
            .numpy()
        )
        scores = np.r_[q.masked_fill(~legal, -np.inf).cpu().numpy(), 0.0]
        if len(cache) >= 32768:
            cache.clear()
        cache[key] = (scores.copy(), self.last)
        return scores

    @torch.no_grad()
    def correct(self, env, episodes):
        """Shrink per-service variance updates based on realized source trajectories."""
        sq = np.zeros(env.stop)
        count = np.zeros(env.stop)
        for row, _ in episodes:
            for step in row["trace"]:
                if "forecast_sd" not in step:
                    continue
                a = env.cohort.slots.index(step["action"])
                sd = max(step["forecast_sd"], 1e-5)
                residual = (risk_logit(step["after"]) - step["forecast_logit"]) / sd
                sq[a] += min(float(residual**2), 25.0)
                count[a] += 1
        multiplier = np.sqrt((sq + 32) / (count + 32))
        self.scale = (
            self.scale
            * torch.as_tensor(multiplier, device=self.device, dtype=self.scale.dtype)
        ).clamp(0.25, 4)
        return {"count": count.tolist(), "scale": self.scale.tolist()}
