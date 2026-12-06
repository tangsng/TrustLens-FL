"""TrustLens-FL: Explainable Runtime Trust Monitoring and Self-Adaptive Aggregation
for Trustworthy Federated Learning Systems.

Shared utilities: seeding, metric helpers, JSON logging.
"""
from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Dict, List

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed python / numpy / torch (CPU + all CUDA devices) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def flatten_tensors(tensors: List[torch.Tensor]) -> torch.Tensor:
    """Concatenate a list of tensors into one flat 1-D vector (on the same device)."""
    return torch.cat([t.reshape(-1) for t in tensors])


def unflatten_vector(vec: torch.Tensor, like: List[torch.Tensor]) -> List[torch.Tensor]:
    """Split a flat vector back into a list of tensors with shapes given by ``like``."""
    out, offset = [], 0
    for ref in like:
        n = ref.numel()
        out.append(vec[offset:offset + n].reshape(ref.shape))
        offset += n
    return out


def last_k_mean(values: List[float], k: int = 10) -> float:
    """Mean of the last ``k`` entries (the paper's ``last-10-round mean`` statistic)."""
    if not values:
        return float("nan")
    return float(np.mean(values[-k:]))


def mean_std(values: List[float], ddof: int = 0) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=ddof)), "n": int(arr.size)}


class JsonLogger:
    """JSONL logger for per-round telemetry and trust decision traces (``mode`` 'w' by default)."""

    def __init__(self, path: str, mode: str = "w"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self._fh = open(path, mode, encoding="utf-8")

    def log(self, record: Dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, default=_to_serializable) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    raise TypeError(f"not serializable: {type(obj)}")


def save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_to_serializable)


class Timer:
    """Context manager returning elapsed wall-clock seconds."""

    def __enter__(self) -> "Timer":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self.t0


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
