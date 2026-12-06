"""Baseline aggregation rules.

Every aggregator takes a flat update matrix ``deltas`` of shape [N, D] (N clients, D
parameters), the per-client sample counts ``n_samples`` [N], and returns the aggregated
flat update [D]. All rules are the standard formulations from the literature.

TrustLens-FL's own aggregation strategies (A0/A1/A2) live in ``trustlens.py`` because
they depend on the trust profile; this module only provides the atomic operators they
share with the baselines (mean, coordinate-wise median, norm clipping).
"""
from __future__ import annotations

from typing import Optional

import torch


# ----------------------------------------------------------------------------- operators

def weighted_mean(deltas: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Σ w_i Δ_i / Σ w_i  with weights ≥ 0."""
    w = weights / weights.sum().clamp_min(1e-12)
    return (w.unsqueeze(1) * deltas).sum(0)


def coordinate_median(deltas: torch.Tensor) -> torch.Tensor:
    """Coordinate-wise median across clients."""
    return deltas.median(dim=0).values


def clip_by_norm(deltas: torch.Tensor, max_norm: torch.Tensor) -> torch.Tensor:
    """Clip each client update so that ‖Δ_i‖ ≤ max_norm (per-client scalar or global)."""
    norms = deltas.norm(dim=1, keepdim=True).clamp_min(1e-12)
    if max_norm.dim() == 0:
        scale = (max_norm / norms).clamp(max=1.0)
    else:
        scale = (max_norm.unsqueeze(1) / norms).clamp(max=1.0)
    return deltas * scale


# ----------------------------------------------------------------------------- baselines

def fed_avg(deltas: torch.Tensor, n_samples: torch.Tensor) -> torch.Tensor:
    return weighted_mean(deltas, n_samples.float())


def krum(deltas: torch.Tensor, n_samples: torch.Tensor, f: int, m: int = 1) -> torch.Tensor:
    """(Multi-)Krum: score each client by the sum of distances to its N-f-2 closest neighbours."""
    n = deltas.shape[0]
    dist = torch.cdist(deltas, deltas) ** 2                       # [N, N]
    closest = max(1, n - f - 2)
    scores = dist.topk(closest, dim=1, largest=False).values.sum(1)
    order = torch.argsort(scores)
    if m == 1:
        return deltas[order[0]]
    sel = order[:m]
    return deltas[sel].mean(0)


def trimmed_mean(deltas: torch.Tensor, beta: float) -> torch.Tensor:
    """Coordinate-wise trimmed mean: drop the top/bottom ``beta`` fraction per coordinate."""
    n = deltas.shape[0]
    k = int(beta * n)
    sorted_d, _ = deltas.sort(dim=0)
    if k == 0:
        return deltas.mean(0)
    return sorted_d[k:n - k].mean(0)


def clip_grad_diff(deltas: torch.Tensor, n_samples: torch.Tensor, tau: Optional[float] = None) -> torch.Tensor:
    """Clip gradient differences (Malinovsky et al., NeurIPS 2024). Each update's difference
    from a reference (the weighted mean) is clipped to a robust threshold ``tau`` (by default the
    median update norm) and then averaged. Clipping *differences* rather than absolute gradients
    bounds the influence of Byzantine updates (large deviations are clipped) while preserving the
    honest signal, without requiring a clean server-side dataset."""
    ref = weighted_mean(deltas, n_samples.float())
    diffs = deltas - ref.unsqueeze(0)
    if tau is None:
        tau = deltas.norm(dim=1).median().clamp_min(1e-12)
    scale = (tau / diffs.norm(dim=1).clamp_min(1e-12)).clamp(max=1.0)
    return ref + weighted_mean(diffs * scale.unsqueeze(1), n_samples.float())


def fltrust(deltas: torch.Tensor, server_delta: torch.Tensor) -> torch.Tensor:
    """FLTrust: ReLU(cos(Δ_i, Δ_server)) weights after clipping each Δ_i to ‖Δ_server‖."""
    server_norm = server_delta.norm().clamp_min(1e-12)
    clipped = clip_by_norm(deltas, server_norm)
    cos = torch.nn.functional.cosine_similarity(clipped, server_delta.unsqueeze(0), dim=1)
    w = torch.relu(cos)
    if w.sum() <= 0:                      # pathological case: no trustworthy client
        return server_delta
    return weighted_mean(clipped, w)


# ----------------------------------------------------------------------------- registry

class AggregatorRegistry:
    """Maps method names to callables ``f(deltas, n_samples, **ctx) -> flat update``."""

    def __init__(self, krum_f: int = 4, trim_beta: float = 0.2):
        self.krum_f = krum_f
        self.trim_beta = trim_beta

    def aggregate(self, method: str, deltas: torch.Tensor, n_samples: torch.Tensor,
                  server_delta: Optional[torch.Tensor] = None) -> torch.Tensor:
        if method == "fedavg":
            return fed_avg(deltas, n_samples)
        if method == "fedprox":
            return fed_avg(deltas, n_samples)            # aggregation identical; loss differs
        if method == "krum":
            return krum(deltas, n_samples, self.krum_f, m=1)
        if method == "multikrum":
            return krum(deltas, n_samples, self.krum_f, m=8)
        if method == "median":
            return coordinate_median(deltas)
        if method == "clipdiff":
            return clip_grad_diff(deltas, n_samples)
        if method == "fltrust":
            if server_delta is None:
                raise ValueError("fltrust requires a server update trained on the root set")
            return fltrust(deltas, server_delta)
        raise ValueError(f"unknown aggregation method {method}")

    @staticmethod
    def needs_server_update(method: str) -> bool:
        return method == "fltrust"
