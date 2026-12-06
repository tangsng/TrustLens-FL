"""Vectorised federated learning engine with an MAPE-K trust loop.

Multi-client local training is *vectorised*: all N client models are stacked into a
single batched parameter tensor and updated in one ``torch.func.vmap`` forward/backward
pass per optimisation step. On a modern GPU this makes a 20-client round take a fraction
of a second, which is what allows the full experimental campaign (hundreds of runs across
seeds, attacks and aggregation rules) to complete on a shared machine.

Round structure (all methods):
  1. broadcast global model  ->  2. vectorised local training (data-level attacks here)
  3. collect updates         ->  4. update-level attacks (SignFlip)
  5. [FLTrust] server update on root set; [TrustLens] Monitor + Analyze + Plan
  6. aggregate (Execute)      ->  7. evaluate global model (and backdoor ASR when relevant)
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from aggregators import AggregatorRegistry
from attacks import AttackConfig, poison_batch, poison_update, stamp_full_trigger
from data import FederatedData
from models import build_model
from trustlens import STRATEGY_NAMES, TrustLens


@dataclass
class RunConfig:
    dataset: str = "cifar10"
    method: str = "trustlens"          # fedavg | fedprox | krum | multikrum | median | clipdiff | fltrust | trustlens
    attack: str = "none"              # none | label_flip | sign_flip | dba
    seed: int = 42
    num_clients: int = 20
    frac_malicious: float = 0.2
    num_malicious: int = 0              # resolved at runtime (consistent across methods)
    dir_alpha: float = 0.5
    rounds: int = 50
    local_steps: int = 40
    batch_size: int = 128
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 0.0
    fedprox_mu: float = 0.01
    attack_start: int = 0             # first round the attack is active
    attack_end: int = -1              # -1 = forever
    sign_scale: float = 1.0
    dba_target: int = 0
    dba_scale: float = 50.0           # model-replacement amplification for DBA
    dba_poison_frac: float = 0.50    # fraction of each malicious batch stamped with the trigger
    root_size: int = 500              # server-side clean set (FLTrust only)
    fltrust_server_steps: int = 40
    fltrust_server_lr: float = 0.05
    krum_f: int = 4
    trim_beta: float = 0.2
    # TrustLens hyper-parameters
    tl_kappa: float = 3.0
    tl_extreme_factor: float = 2.0
    tl_tau_low: float = 0.05
    tl_tau_high: float = 0.40
    tl_beta: float = 0.85              # trust-score persistence across rounds
    tl_min_consensus: float = 0.1      # below this mean alignment the anti-alignment rule is suspended
    eval_batch: int = 2048
    log_every: int = 1


class VectorizedFLEngine:
    def __init__(self, cfg: RunConfig, data: FederatedData, device: torch.device):
        self.cfg = cfg
        self.data = data
        self.device = device
        self.num_clients = cfg.num_clients
        self.attack = AttackConfig(
            name=cfg.attack, malicious_ids=list(data.malicious_ids),
            start=cfg.attack_start, end=(None if cfg.attack_end < 0 else cfg.attack_end),
            scale=(cfg.sign_scale if cfg.attack == "sign_flip" else cfg.dba_scale),
            target_class=cfg.dba_target, poison_frac=cfg.dba_poison_frac,
        )

        # Template model (no parameters are trained directly; used by functional_call).
        self.template = build_model(cfg.dataset).to(device)
        self.template.eval()                       # no dropout/BN, but keep a fixed mode
        self.eval_model = copy.deepcopy(self.template).to(device)

        # Stacked per-client parameters [N, ...]; every leaf requires grad for vmap(grad).
        self.params: Dict[str, torch.Tensor] = {}
        self.global_params: Dict[str, torch.Tensor] = {}
        for name, p in self.template.named_parameters():
            stacked = p.detach().clone().unsqueeze(0).repeat(self.num_clients, *([1] * p.dim()))
            self.params[name] = stacked.requires_grad_(True)
            self.global_params[name] = p.detach().clone()
        self.buffers = dict(self.template.named_buffers())   # empty: normalisation-free nets

        self.param_shapes = [p.shape for p in self.template.parameters()]
        self.param_names = [n for n, _ in self.template.named_parameters()]
        self.n_samples = torch.tensor([len(y) for y in data.client_y], device=device, dtype=torch.float32)

        self.registry = AggregatorRegistry(krum_f=cfg.krum_f, trim_beta=cfg.trim_beta)
        self.trustlens = TrustLens(kappa=cfg.tl_kappa, extreme_factor=cfg.tl_extreme_factor,
                                   tau_low=cfg.tl_tau_low, tau_high=cfg.tl_tau_high,
                                   beta=cfg.tl_beta, min_consensus=cfg.tl_min_consensus) \
            if cfg.method == "trustlens" else None

    # ------------------------------------------------------------------ parameter plumbing

    def _stack_to_flat(self, params: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([params[n].reshape(self.num_clients, -1) for n in self.param_names], dim=1)

    def _flat_to_dict(self, flat: torch.Tensor) -> Dict[str, torch.Tensor]:
        out, off = {}, 0
        for name, shape in zip(self.param_names, self.param_shapes):
            n = int(torch.Size(shape).numel())
            out[name] = flat[off:off + n].reshape(shape)
            off += n
        return out

    def _global_flat(self) -> torch.Tensor:
        return torch.cat([self.global_params[n].reshape(-1) for n in self.param_names])

    def _set_global_from_flat(self, flat: torch.Tensor) -> None:
        self.global_params = {k: v.detach() for k, v in self._flat_to_dict(flat).items()}

    def _set_clients_to_global(self) -> None:
        for name in self.param_names:
            self.params[name].data.copy_(self.global_params[name].unsqueeze(0).expand_as(self.params[name]))

    # ------------------------------------------------------------------ losses (vmap-compatible)

    def _local_loss(self, p, buffers, x, y, g):
        out = functional_call(self.template, (p, buffers), (x,))
        loss = F.cross_entropy(out, y)
        if self.cfg.method == "fedprox" and self.cfg.fedprox_mu > 0:
            prox = sum(((p[n] - g[n]) ** 2).sum() for n in self.param_names)
            loss = loss + 0.5 * self.cfg.fedprox_mu * prox
        return loss

    # ------------------------------------------------------------------ local training

    def _sample_batches(self) -> List[torch.Tensor]:
        """One local batch per client, sampled with replacement from that client's shard."""
        idxs = []
        for i in range(self.num_clients):
            n = len(self.data.client_y[i])
            idxs.append(torch.randint(0, n, (self.cfg.batch_size,), device=self.device))
        return idxs

    def _gather_batches(self, idxs, round_idx):
        xs, ys = [], []
        for i, idx in enumerate(idxs):
            x = self.data.client_x[i][idx]
            y = self.data.client_y[i][idx]
            x, y = poison_batch(x, y, self.attack, round_idx, i, self.data.num_classes)
            xs.append(x)
            ys.append(y)
        return torch.stack(xs), torch.stack(ys)

    def local_train(self, round_idx: int) -> torch.Tensor:
        cfg = self.cfg
        self._set_clients_to_global()
        momentum_buf = {n: torch.zeros_like(p) for n, p in self.params.items()}
        grad_fn = vmap(grad(self._local_loss), in_dims=(0, None, 0, 0, None))

        for _ in range(cfg.local_steps):
            idxs = self._sample_batches()
            xs, ys = self._gather_batches(idxs, round_idx)
            grads = grad_fn(self.params, self.buffers, xs, ys, self.global_params)
            with torch.no_grad():
                for n in self.param_names:
                    momentum_buf[n].mul_(cfg.momentum).add_(grads[n])
                    self.params[n].sub_(cfg.lr * momentum_buf[n])
                    if cfg.weight_decay > 0:
                        self.params[n].sub_(cfg.lr * cfg.weight_decay * self.params[n])

        deltas = self._stack_to_flat(self.params) - self._global_flat().unsqueeze(0)   # [N, D]
        # Update-level attacks (SignFlip): tamper the *uploaded* update.
        for i in range(self.num_clients):
            deltas[i] = poison_update(deltas[i], self.attack, round_idx, i)
        return deltas.detach()

    # ------------------------------------------------------------------ FLTrust server update

    def _server_update(self) -> torch.Tensor:
        cfg = self.cfg
        before = self._global_flat().detach().clone()
        server_params = {k: v.detach().clone().requires_grad_(True) for k, v in self.global_params.items()}
        opt = torch.optim.SGD(server_params.values(), lr=cfg.fltrust_server_lr, momentum=cfg.momentum)
        n = len(self.data.root_y)
        for step in range(cfg.fltrust_server_steps):
            idx = torch.randint(0, n, (cfg.batch_size,), device=self.device)
            x, y = self.data.root_x[idx], self.data.root_y[idx]
            out = functional_call(self.template, (server_params, self.buffers), (x,))
            loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        after = torch.cat([server_params[n].reshape(-1) for n in self.param_names])
        return after - before

    # ------------------------------------------------------------------ evaluation

    def evaluate(self, round_idx: int) -> Dict[str, float]:
        state = {k: v.detach() for k, v in self._flat_to_dict(self._global_flat()).items()}
        self.eval_model.load_state_dict(state)
        self.eval_model.eval()
        correct, total, loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for x, y in _iter_batches(self.data.test_x, self.data.test_y, self.cfg.eval_batch):
                out = self.eval_model(x)
                loss_sum += F.cross_entropy(out, y, reduction="sum").item()
                correct += (out.argmax(1) == y).sum().item()
                total += y.numel()
        metrics = {"accuracy": correct / total, "test_loss": loss_sum / total}

        if self.attack.name == "dba":
            # Attack success rate: stamp the full trigger on all test inputs, measure the
            # fraction predicted as the target class among non-target samples.
            with torch.no_grad():
                preds = []
                for x, _ in _iter_batches(self.data.test_x, self.data.test_y, self.cfg.eval_batch):
                    preds.append(self.eval_model(stamp_full_trigger(x)).argmax(1))
                preds = torch.cat(preds)
            mask = self.data.test_y != self.attack.target_class
            metrics["backdoor_asr"] = (preds[mask] == self.attack.target_class).float().mean().item()
        return metrics

    # ------------------------------------------------------------------ MAPE-K round

    def run_round(self, round_idx: int) -> Dict[str, object]:
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        record: Dict[str, object] = {"round": round_idx}

        sync(); t0 = time.perf_counter()
        deltas = self.local_train(round_idx)
        sync(); record["t_train"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        server_delta = self._server_update() if self.registry.needs_server_update(self.cfg.method) else None
        sync(); record["t_server"] = time.perf_counter() - t0

        # Monitor + Analyze + Plan (TrustLens only) -- this is the runtime overhead we report.
        t0 = time.perf_counter()
        profile = self.trustlens.analyze(deltas) if self.trustlens is not None else None
        sync(); record["t_monitor"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        if profile is not None:
            agg = self.trustlens.aggregate(profile, deltas, self.n_samples)
        else:
            agg = self.registry.aggregate(self.cfg.method, deltas, self.n_samples, server_delta)
        self._set_global_from_flat(self._global_flat() + agg)
        sync(); record["t_aggregate"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        metrics = self.evaluate(round_idx)
        sync(); record["t_eval"] = time.perf_counter() - t0
        record.update(metrics)

        if profile is not None:
            record["trust"] = profile.summary()
            record["attack_active"] = self.attack.is_active(round_idx)
        return record


def _iter_batches(x: torch.Tensor, y: torch.Tensor, bs: int):
    for i in range(0, len(y), bs):
        yield x[i:i + bs], y[i:i + bs]
