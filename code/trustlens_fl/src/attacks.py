"""Poisoning attack models.

Attacks act at two levels:
  * data-level  (LabelFlip, DBA backdoor)  -- malicious clients train on tampered batches;
  * update-level (SignFlip)                -- the client negates its update before upload.

A malicious client is "active" only inside the attack window ``[start, end)`` (rounds);
outside the window it behaves exactly like a benign client. This models threats that
appear and disappear at runtime, which is the dynamic scenario of RQ2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class AttackConfig:
    name: str                                   # none | label_flip | sign_flip | dba
    malicious_ids: list                          # ids of malicious clients
    start: int = 0                              # first round the attack is active
    end: Optional[int] = None                   # exclusive end (None = forever)
    scale: float = 1.0                          # SignFlip scaling factor
    target_class: int = 0                       # DBA target label
    poison_frac: float = 0.50                   # DBA: fraction of each local batch that gets the trigger

    def is_active(self, round_idx: int) -> bool:
        if self.name == "none" or not self.malicious_ids:
            return False
        if round_idx < self.start:
            return False
        if self.end is not None and round_idx >= self.end:
            return False
        return True


def _trigger_value(x: torch.Tensor) -> float:
    """Trigger pixel value in the normalised input space (max of the batch)."""
    return float(x.max())


def apply_label_flip(x: torch.Tensor, y: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Label flipping: y -> (num_classes - 1 - y)."""
    return (num_classes - 1 - y) % num_classes


def apply_dba_trigger(x: torch.Tensor, y: torch.Tensor, client_rank: int,
                      num_malicious: int, target_class: int, poison_frac: float) -> torch.Tensor:
    """Distributed Backdoor Attack: each malicious client stamps *one* corner patch.

    ``client_rank`` in [0, num_malicious) selects the corner. At evaluation the full
    (4-corner) trigger is stamped to measure the attack success rate.
    """
    h, w = x.shape[-2], x.shape[-1]
    patch = 2
    corners = [(0, 0), (0, w - patch), (h - patch, 0), (h - patch, w - patch)]
    r0, c0 = corners[client_rank % 4]
    n = x.shape[0]
    k = max(1, int(round(poison_frac * n)))
    poison_idx = torch.randperm(n, device=x.device)[:k]
    val = _trigger_value(x)
    stamped = x.clone()
    stamped[poison_idx, :, r0:r0 + patch, c0:c0 + patch] = val
    new_y = y.clone()
    new_y[poison_idx] = target_class
    return stamped, new_y


def stamp_full_trigger(x: torch.Tensor) -> torch.Tensor:
    """Stamp the complete 4-corner trigger on a batch (for ASR evaluation)."""
    h, w = x.shape[-2], x.shape[-1]
    patch = 2
    val = _trigger_value(x)
    out = x.clone()
    out[..., :patch, :patch] = val
    out[..., :patch, -patch:] = val
    out[..., -patch:, :patch] = val
    out[..., -patch:, -patch:] = val
    return out


def poison_update(delta: torch.Tensor, attack: AttackConfig, round_idx: int,
                   client_id: int) -> torch.Tensor:
    """Update-level tampering applied to the *uploaded* update.

    * SignFlip: negate (and optionally scale) the update.
    * DBA: model-replacement scaling (as in the original DBA paper) so that the backdoor
      survives averaging when malicious clients are a minority.
    """
    if not attack.is_active(round_idx) or client_id not in attack.malicious_ids:
        return delta
    if attack.name == "sign_flip":
        return -attack.scale * delta
    if attack.name == "dba" and attack.scale != 1.0:
        return attack.scale * delta
    return delta


def poison_batch(x: torch.Tensor, y: torch.Tensor, attack: AttackConfig, round_idx: int,
                 client_id: int, num_classes: int) -> tuple:
    """Data-level tampering (LabelFlip / DBA) applied to one local batch."""
    if not attack.is_active(round_idx) or client_id not in attack.malicious_ids:
        return x, y
    if attack.name == "label_flip":
        return x, apply_label_flip(x, y, num_classes)
    if attack.name == "dba":
        rank = attack.malicious_ids.index(client_id)
        return apply_dba_trigger(x, y, rank, len(attack.malicious_ids), attack.target_class, attack.poison_frac)
    return x, y
