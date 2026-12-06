"""Run one federated learning experiment (dataset x attack x method x seed).

Outputs (under ``--out/<exp_name>/``):
  config.json    -- full run configuration
  rounds.jsonl   -- per-round telemetry: accuracy, loss, ASR, timings, trust decisions
  summary.json   -- headline statistics (last-10-round mean, std, detection metrics)

Usage:
  python run_experiment.py --dataset cifar10 --attack sign_flip --method trustlens --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np
import torch

from data import load_federated_data, label_distribution
from fed_engine import RunConfig, VectorizedFLEngine
from trustlens import MONITOR_VERSION, STRATEGY_NAMES
from utils import JsonLogger, last_k_mean, save_json, set_seed, sync_cuda


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "fmnist"])
    p.add_argument("--method", default="trustlens",
                   choices=["fedavg", "fedprox", "krum", "multikrum", "median", "clipdiff", "fltrust", "trustlens"])
    p.add_argument("--attack", default="none", choices=["none", "label_flip", "sign_flip", "dba"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--clients", type=int, default=20)
    p.add_argument("--frac-mal", type=float, default=0.2)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--local-steps", type=int, default=40)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--attack-start", type=int, default=0)
    p.add_argument("--attack-end", type=int, default=-1)
    p.add_argument("--sign-scale", type=float, default=1.0)
    p.add_argument("--dba-target", type=int, default=0)
    p.add_argument("--dba-scale", type=float, default=50.0)
    p.add_argument("--dba-poison-frac", type=float, default=0.5)
    p.add_argument("--tl-kappa", type=float, default=3.0)
    p.add_argument("--tl-tau-low", type=float, default=0.05)
    p.add_argument("--tl-tau-high", type=float, default=0.40)
    p.add_argument("--tl-beta", type=float, default=0.85)
    p.add_argument("--tl-min-consensus", type=float, default=0.1)
    p.add_argument("--out", default=os.environ.get("TRUSTLENS_OUT", "results"))
    p.add_argument("--data-dir", default=os.environ.get("TRUSTLENS_DATA", os.path.expanduser("~/data")))
    p.add_argument("--tag", default="")
    return p.parse_args()


def experiment_name(a: argparse.Namespace) -> str:
    frac = 0.0 if a.attack == "none" else a.frac_mal
    name = f"{a.dataset}_{a.attack}_a{a.alpha}_m{int(round(frac * 100))}_{a.method}_s{a.seed}"
    if a.attack not in ("none",) and (a.attack_start > 0 or a.attack_end > 0):
        name += f"_dyn{a.attack_start}-{a.attack_end}"
    if a.tag:
        name += f"_{a.tag}"
    return name


def detection_metrics(rounds: list, malicious_ids: list, num_clients: int) -> dict:
    """Explanation fidelity of the trust diagnostics against the ground truth.

    A client counts as *positively untrusted* in a round iff it is malicious **and** the
    attack is active in that round (inactive malicious clients behave benignly, so flagging
    them would be a false alarm).
    """
    tp = fp = fn = tn = 0
    benign_flagged = benign_total = 0
    for r in rounds:
        if "trust" not in r:
            continue
        flagged = set(r["trust"]["untrusted_ids"])
        active = bool(r.get("attack_active", False))
        for i in range(num_clients):
            is_bad = active and (i in malicious_ids)
            is_flag = i in flagged
            if is_bad and is_flag: tp += 1
            elif (not is_bad) and is_flag: fp += 1
            elif is_bad and (not is_flag): fn += 1
            else: tn += 1
            if not is_bad:
                benign_total += 1
                benign_flagged += int(is_flag)
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and not np.isnan(prec + rec) else float("nan")
    return {"det_precision": prec, "det_recall": rec, "det_f1": f1,
            "benign_exclusion_rate": benign_flagged / benign_total if benign_total else float("nan")}


def main() -> None:
    a = parse_args()
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = RunConfig(
        dataset=a.dataset, method=a.method, attack=a.attack, seed=a.seed,
        num_clients=a.clients, frac_malicious=a.frac_mal, dir_alpha=a.alpha,
        rounds=a.rounds, local_steps=a.local_steps, batch_size=a.batch, lr=a.lr,
        attack_start=a.attack_start, attack_end=a.attack_end, sign_scale=a.sign_scale,
        dba_target=a.dba_target, dba_scale=a.dba_scale, dba_poison_frac=a.dba_poison_frac,
        tl_kappa=a.tl_kappa, tl_tau_low=a.tl_tau_low, tl_tau_high=a.tl_tau_high,
        tl_beta=a.tl_beta, tl_min_consensus=a.tl_min_consensus,
    )
    name = experiment_name(a)
    out_dir = os.path.join(a.out, name)
    os.makedirs(out_dir, exist_ok=True)
    # A fresh run must not inherit records of an earlier (e.g. crashed) attempt: remove any
    # stale per-round log and summary before starting.
    for stale in ("rounds.jsonl", "summary.json"):
        try:
            os.remove(os.path.join(out_dir, stale))
        except FileNotFoundError:
            pass

    num_mal = max(1, int(round(a.frac_mal * a.clients))) if a.attack != "none" else 0
    data = load_federated_data(a.dataset, a.clients, a.alpha, a.seed, root_size=cfg.root_size,
                               num_malicious=num_mal, data_dir=a.data_dir, device=device)
    cfg.num_malicious = num_mal

    engine = VectorizedFLEngine(cfg, data, device)
    logger = JsonLogger(os.path.join(out_dir, "rounds.jsonl"))

    save_json({"config": vars(a), "malicious_ids": data.malicious_ids,
               "client_sizes": [len(y) for y in data.client_y],
               "label_distribution": label_distribution(data.client_y, data.num_classes).tolist(),
               "device": str(device), "torch": torch.__version__,
               "monitor_version": MONITOR_VERSION},
              os.path.join(out_dir, "config.json"))

    print(f"[{name}] device={device} clients={a.clients} mal={data.malicious_ids} "
          f"attack={a.attack}[{a.attack_start},{a.attack_end}) method={a.method}", flush=True)

    rounds = []
    t_start = time.perf_counter()
    for r in range(a.rounds):
        rec = engine.run_round(r)
        rounds.append(rec)
        logger.log(rec)
        if r % 5 == 0 or r == a.rounds - 1:
            tr = rec.get("trust", {})
            print(f"  round {r:3d} acc={rec['accuracy']:.4f} loss={rec['test_loss']:.3f}"
                  + (f" asr={rec['backdoor_asr']:.3f}" if "backdoor_asr" in rec else "")
                  + (f" rho={tr.get('rho_hat', 0):.2f} {tr.get('strategy', '')}" if tr else "")
                  + f" t_train={rec['t_train']:.2f}s", flush=True)
    logger.close()

    acc = [r["accuracy"] for r in rounds]
    summary = {
        "exp": name,
        "final_acc": acc[-1],
        "last10_acc_mean": last_k_mean(acc, 10),
        "last10_acc_std": float(np.std(acc[-10:], ddof=0)),
        "best_acc": max(acc),
        "last5_loss_mean": last_k_mean([r["test_loss"] for r in rounds], 5),
        "malicious_ids": data.malicious_ids,
        "wall_time_s": time.perf_counter() - t_start,
        "mean_round_time_s": float(np.mean([sum(r[k] for k in ("t_train", "t_server", "t_monitor", "t_aggregate", "t_eval")) for r in rounds])),
        "mean_t_train_s": float(np.mean([r["t_train"] for r in rounds])),
        "mean_t_server_s": float(np.mean([r["t_server"] for r in rounds])),
        "mean_t_monitor_s": float(np.mean([r["t_monitor"] for r in rounds])),
        "mean_t_aggregate_s": float(np.mean([r["t_aggregate"] for r in rounds])),
    }
    if "backdoor_asr" in rounds[0]:
        summary["last10_asr_mean"] = last_k_mean([r["backdoor_asr"] for r in rounds], 10)
    if a.method == "trustlens":
        summary.update(detection_metrics(rounds, data.malicious_ids, a.clients))
        summary["strategy_counts"] = {STRAT: sum(1 for r in rounds if r.get("trust", {}).get("strategy") == STRAT)
                                      for STRAT in ("A0_fedavg", "A1_trust_weighted", "A2_median")}
    save_json(summary, os.path.join(out_dir, "summary.json"))
    print(f"[{name}] DONE last10_acc={summary['last10_acc_mean']:.4f} "
          + (f"asr={summary.get('last10_asr_mean', float('nan')):.3f} " if "last10_asr_mean" in summary else "")
          + (f"detF1={summary.get('det_f1', float('nan')):.3f} benign_excl={summary.get('benign_exclusion_rate', float('nan')):.3f} " if a.method == "trustlens" else "")
          + f"time={summary['wall_time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
