"""TrustLens-FL: explainable runtime trust monitoring + self-adaptive aggregation.

The layer follows the MAPE-K reference model for self-adaptive systems:

  * Monitor   -- collect per-client updates (and their norms) at the end of a round.
  * Analyze  -- compute four *explainable* trust indicators, each converted to a robust
                 (MAD-standardised) ONE-SIDED anomaly z-score; evidence is accumulated per
                 client, and each client's trust score is a smoothed average across rounds.
  * Plan      -- estimate the fraction of untrusted clients rho_hat and select one of
                 three aggregation strategies (A0 / A1 / A2).
  * Execute  -- apply the selected aggregation rule.
  * Knowledge -- previous-round updates (temporal indicator) and the per-client trust state.

Every decision is a deterministic function of the observed updates and published
thresholds, so it can be audited: for any flagged client the trace states exactly which
indicators fired and by how much they exceeded the threshold ``kappa``.

Version 5 (MONITOR_VERSION = 5) -- the algorithm evaluated in the paper:
  * one-sided robust z-scores: an indicator is anomalous only in the direction an attack
    can produce it -- the norm indicator only fires HIGH, the direction / peer / temporal
    indicators only fire LOW (less aligned / less consistent with the honest behaviour).
  * persistent trust: an exponential moving average of the per-round score across rounds,
    T_i = beta*T_i + (1-beta)*exp(-exceed_i), so distrust decays slowly while a client
    behaves suspiciously and recovers quickly once it returns to normal.
  * consensus-reliability gate: the anti-alignment clause and the directional gate of A1
    compare each update against the consensus direction, which is only meaningful when a
    consensus exists (mean positive alignment >= min_consensus = 0.1). Under strongly
    non-IID data the honest clients disagree among themselves and the clause is suspended
    rather than flagging them.
  * two-pass directional gate in A1: a first gate against the median consensus drops clearly
    anti-aligned updates (sign flips), then the consensus is refined as the weighted mean of
    the survivors and the gate is re-evaluated, so a flip that is only MILDLY anti-aligned
    with the median becomes clearly anti-aligned with the aligned-majority direction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from aggregators import clip_by_norm, coordinate_median, weighted_mean

MONITOR_VERSION = 5
INDICATOR_NAMES = ["norm", "direction", "peer", "temporal"]
STRATEGY_NAMES = {0: "A0_fedavg", 1: "A1_trust_weighted", 2: "A2_median"}


@dataclass
class TrustProfile:
    """Per-round trust diagnostics (all tensors on the aggregation device)."""
    z: torch.Tensor              # [N, 4] one-sided robust z-scores per indicator
    evidence: torch.Tensor       # [N] number of indicators beyond kappa (this round)
    untrusted: torch.Tensor      # [N] bool: 2+ indicators > kappa, one > extreme, or T < 0.5
    trust_scores: torch.Tensor   # [N] in (0, 1] -- smoothed across rounds (used by A1)
    round_trust: torch.Tensor    # [N] in (0, 1] -- this-round score exp(-exceed)
    rho_hat: float               # estimated fraction of untrusted clients
    strategy: int                # 0 / 1 / 2
    ind_median: torch.Tensor     # [4] robust centres (for the audit log)
    ind_scale: torch.Tensor      # [4] robust scales
    norm_clip: float             # norm bound used by A1
    kappa: float = 3.0           # evidence threshold (copied from the monitor)
    cos_consensus: torch.Tensor = None   # [N] cosine with the median consensus (A1 weights)
    consensus_reliability: float = 0.0   # mean positive alignment of the round
    use_direction: bool = True           # whether the anti-alignment clause / gate apply
    z_cos: torch.Tensor = None   # [N, N] pairwise cosine matrix (explanation artefacts)

    def summary(self) -> Dict[str, object]:
        return {
            "rho_hat": self.rho_hat,
            "strategy": STRATEGY_NAMES[self.strategy],
            "n_untrusted": int(self.untrusted.sum()),
            "untrusted_ids": torch.nonzero(self.untrusted).flatten().tolist(),
            "trust_scores": self.trust_scores.tolist(),
            "round_trust": self.round_trust.tolist(),
            "cos_consensus": self.cos_consensus.tolist(),
            "consensus_reliability": self.consensus_reliability,
            "use_direction": bool(self.use_direction),
            "z": self.z.tolist(),
            "evidence": self.evidence.tolist(),
            "ind_median": self.ind_median.tolist(),
            "ind_scale": self.ind_scale.tolist(),
            "norm_clip": self.norm_clip,
        }


class TrustLens:
    """Runtime trust monitor and aggregation reconfiguration controller.

    Parameters
    ----------
    kappa          : per-indicator robust z threshold for "moderately anomalous".
    extreme_factor : a single indicator above ``extreme_factor * kappa`` is "extremely anomalous".
    tau_low        : rho_hat below this -> strategy A0 (FedAvg).
    tau_high       : rho_hat at/above this -> strategy A2 (median); in between -> A1.
    recovery       : (unused placeholder, kept for config compatibility)
    beta           : persistence of the trust score across rounds (0..1; higher = longer memory).
    min_consensus  : below this mean positive alignment the consensus direction is deemed
                     unreliable and the anti-alignment clause / directional gate are suspended.
                     Set low (0.1) so the clause stays active at moderate heterogeneity where a
                     sign flip is still a clear anti-alignment, while suspending it only under
                     extreme non-IID divergence.
    min_scale      : floor on the MAD scale, avoiding division by ~0 in degenerate rounds.
    """

    def __init__(self, kappa: float = 3.0, extreme_factor: float = 2.0,
                 tau_low: float = 0.05, tau_high: float = 0.40,
                 recovery: float = 0.1, beta: float = 0.85,
                 min_consensus: float = 0.1, min_scale: float = 1e-3):
        self.kappa = kappa
        self.extreme_factor = extreme_factor
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.beta = beta
        self.min_consensus = min_consensus
        self.min_scale = min_scale
        self.prev_deltas: Optional[torch.Tensor] = None   # Knowledge: previous round updates
        self.trust_state: Optional[torch.Tensor] = None   # Knowledge: persistent trust T [N]

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _robust_score(values: torch.Tensor, min_scale: float, side: str) -> tuple:
        """ONE-SIDED MAD-standardised anomaly score.

        ``side="upper"`` flags only values ABOVE the median (anomaly = large),
        ``side="lower"`` flags only values BELOW the median (anomaly = small / misaligned).
        A value on the non-anomalous side yields exactly 0, so honest clients that are
        merely *more* aligned/consistent than the population are never flagged.
        """
        med = values.median()
        mad = (values - med).abs().median()
        scale = torch.clamp(1.4826 * mad, min=min_scale)
        if side == "upper":
            return torch.relu(values - med) / scale, med, scale
        return torch.relu(med - values) / scale, med, scale

    # ------------------------------------------------------------------ Analyze

    def analyze(self, deltas: torch.Tensor) -> TrustProfile:
        n = deltas.shape[0]
        eps = 1e-12

        # I1 -- norm anomaly on the log scale (heavy-tailed update norms). One-sided HIGH:
        # only an abnormally LARGE update is an attack signature (e.g. amplified backdoor).
        log_norm = torch.log(deltas.norm(dim=1) + eps)
        z1, m1, s1 = self._robust_score(log_norm, self.min_scale, "upper")

        # I2 -- directional consistency with the coordinate-wise consensus direction.
        # One-sided LOW: only a client LESS aligned than the population (in particular one
        # anti-aligned, as a sign flip) is anomalous.
        consensus = coordinate_median(deltas)
        cos_c = torch.nn.functional.cosine_similarity(deltas, consensus.unsqueeze(0), dim=1)
        z2, m2, s2 = self._robust_score(cos_c, self.min_scale, "lower")

        # I3 -- peer consistency: mean cosine to *all* other clients (excluding self).
        # Using the population mean (rather than k nearest neighbours) makes the indicator
        # robust to colluding minorities: a minority of mutually-aligned malicious updates
        # is anti-aligned with the benign majority. One-sided LOW.
        sim = torch.nn.functional.cosine_similarity(deltas.unsqueeze(1), deltas.unsqueeze(0), dim=2)
        sim.fill_diagonal_(0.0)
        peer_cos = sim.sum(1) / max(1, n - 1)
        z3, m3, s3 = self._robust_score(peer_cos, self.min_scale, "lower")

        # I4 -- temporal consistency with the client's own previous update (Knowledge).
        # One-sided LOW: a sudden loss of self-consistency is the anomaly.
        if self.prev_deltas is not None:
            cos_t = torch.nn.functional.cosine_similarity(deltas, self.prev_deltas, dim=1)
            z4, m4, s4 = self._robust_score(cos_t, self.min_scale, "lower")
        else:
            z4, m4, s4 = torch.zeros_like(z1), torch.zeros((), device=deltas.device), torch.ones((), device=deltas.device)

        z = torch.stack([z1, z2, z3, z4], dim=1)                       # [N, 4]
        evidence = (z > self.kappa).sum(dim=1)                       # [N]
        # Per-round soft score: 1 within all thresholds, exponentially decreasing with the
        # summed exceedance over kappa.
        exceed = torch.relu(z - self.kappa).sum(dim=1)
        round_trust = torch.exp(-exceed)

        # Persistent trust: exponential moving average across rounds (v4: the asymmetric
        # running-minimum variant was abandoned because it made false positives sticky and
        # regressed the benign / heavy-contamination regimes).
        if self.trust_state is None:
            self.trust_state = torch.ones_like(round_trust)
        self.trust_state = self.beta * self.trust_state + (1.0 - self.beta) * round_trust
        trust = self.trust_state

        # Consensus reliability gate: the anti-alignment clause (and the directional gate of A1)
        # compare each update against the consensus direction. This comparison is only
        # meaningful when a consensus direction EXISTS -- i.e. when the mean positive alignment
        # of the population is large enough. Under strongly non-IID data the honest clients
        # disagree among themselves and the clause is suspended rather than flagging them.
        consensus_reliability = float(torch.relu(cos_c).mean())
        use_direction = consensus_reliability >= self.min_consensus

        # Decision rule (auditable): a client is untrusted if (a) at least two indicators are
        # moderately anomalous, (b) a single indicator is extremely anomalous
        # (> extreme_factor * kappa), (c) its persistent trust has not recovered (T < 0.5), or
        # (d) -- only when the consensus is reliable -- its update is ANTI-aligned (c_i < 0).
        extreme = self.extreme_factor * self.kappa
        untrusted = (evidence >= 2) | (z.max(dim=1).values > extreme) | (trust < 0.5)
        if use_direction:
            untrusted = untrusted | (cos_c < 0)

        rho_hat = float(untrusted.float().mean())

        # Plan: strategy selection from the estimated contamination level.
        if rho_hat < self.tau_low:
            strategy = 0
        elif rho_hat < self.tau_high:
            strategy = 1
        else:
            strategy = 2

        median_norm = deltas.norm(dim=1).median()
        profile = TrustProfile(
            z=z, evidence=evidence, untrusted=untrusted, trust_scores=trust,
            round_trust=round_trust, rho_hat=rho_hat, strategy=strategy,
            ind_median=torch.stack([m1, m2, m3, m4]),
            ind_scale=torch.stack([s1, s2, s3, s4]),
            norm_clip=float(median_norm),
            kappa=float(self.kappa),
            cos_consensus=cos_c,
            consensus_reliability=consensus_reliability,
            use_direction=use_direction,
            z_cos=sim,
        )
        self.prev_deltas = deltas.detach().clone()                   # update Knowledge
        return profile

    # ------------------------------------------------------------------ Execute

    def aggregate(self, profile: TrustProfile, deltas: torch.Tensor,
                  n_samples: torch.Tensor) -> torch.Tensor:
        if profile.strategy == 0:
            # A0: plain FedAvg -- no robustness overhead in the "healthy" regime.
            return weighted_mean(deltas, n_samples.float())
        if profile.strategy == 1:
            # A1: norm clipping + a direction-aware trust weight. The directional gate is
            # applied in TWO passes: a first gate against the median consensus drops clearly
            # anti-aligned updates (sign flips), then the consensus is REFINED as the weighted
            # mean of the surviving clients and the gate is re-evaluated against it. This makes
            # a sign flip -- which under non-IID data is only MILDLY anti-aligned with the
            # median -- clearly anti-aligned with the refined (aligned-majority) direction, the
            # same principle FLTrust uses but with a root-free reference.
            clipped = clip_by_norm(deltas, torch.tensor(profile.norm_clip, device=deltas.device))
            trust_n = profile.trust_scores * n_samples.float()
            if profile.use_direction:
                gate1 = (profile.cos_consensus >= 0).float()
            else:
                gate1 = torch.ones_like(profile.cos_consensus)
            weights = gate1 * trust_n
            if profile.use_direction and bool((gate1 < 1).any()):
                refined = weighted_mean(clipped, weights.clamp_min(1e-12))
                cos2 = torch.nn.functional.cosine_similarity(
                    clipped, refined.unsqueeze(0), dim=1)
                weights = (cos2 >= 0).float() * trust_n
            if weights.sum() <= 0:
                return coordinate_median(clipped)
            return weighted_mean(clipped, weights)
        # A2: coordinate-wise median under heavy contamination.
        return coordinate_median(deltas)

    # ------------------------------------------------------------------ explanation

    @staticmethod
    def explain_client(profile: TrustProfile, client_id: int) -> Dict[str, object]:
        """Human-readable decision record for one client (the audit trail unit).

        Example: ``{"client": 7, "fired_indicators": ["norm", "direction"], "evidence": 2,
        "untrusted": true, "z": {"norm": 8.2, "direction": 5.1, ...}}`` -- the flag is
        justified by exactly the indicators that exceeded ``kappa`` and by how much, and by
        the persistent-trust clause when the client has not yet recovered.
        """
        z = profile.z[client_id].tolist()
        fired = [INDICATOR_NAMES[i] for i in range(len(z)) if z[i] > profile.kappa]
        return {
            "client": client_id,
            "z": dict(zip(INDICATOR_NAMES, z)),
            "fired_indicators": fired,
            "evidence": int(profile.evidence[client_id]),
            "untrusted": bool(profile.untrusted[client_id]),
            "trust_score": float(profile.trust_scores[client_id]),
            "round_trust": float(profile.round_trust[client_id]),
            "anti_aligned": bool(profile.cos_consensus[client_id] < 0),
            "persistent_untrusted": bool(profile.trust_scores[client_id] < 0.5),
        }
