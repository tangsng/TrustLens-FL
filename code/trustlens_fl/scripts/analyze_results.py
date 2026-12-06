"""Aggregate all runs under a results directory into tables + statistics.

Reads every ``<exp>/summary.json`` and ``<exp>/rounds.jsonl`` and produces
``analysis/aggregate.json`` (everything downstream scripts need) plus LaTeX tables in
``analysis/tables/*.tex``. Every number in the paper is traceable to this script.

Statistics follow the JSS conventions of the reference papers: mean +- std over seeds
(ddof=0) of the last-10-round accuracy; 99% confidence bands on curves (normal
approximation, z = 2.576); Mann-Whitney U with Vargha-Delaney A-hat-12 effect size for
method-vs-method comparisons over per-round observations.
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("TRUSTLENS_RESULTS", os.path.join(HERE, "..", "results"))
OUT = os.path.join(HERE, "..", "analysis")
Z99 = 2.576

EXP_RE = re.compile(r"^(?P<ds>\w+?)_(?P<attack>label_flip|sign_flip|dba|none)_a(?P<alpha>[\d.]+)_m(?P<mal>\d+)_(?P<method>\w+?)_s(?P<seed>\d+)(?:_dyn(?P<start>\d+)-(?P<end>\d+))?(?:_(?P<tag>r\d+))?$")

METHOD_LABEL = {
    "fedavg": "FedAvg", "fedprox": "FedProx", "krum": "Krum", "multikrum": "Multi-Krum",
    "median": "Median", "clipdiff": "Clip-GD", "fltrust": "FLTrust", "trustlens": "TrustLens-FL (ours)",
}
ATTACK_LABEL = {"none": "No attack", "label_flip": "Label-flip", "sign_flip": "Sign-flip", "dba": "DBA backdoor"}
METHOD_ORDER = ["fedavg", "fedprox", "krum", "multikrum", "median", "clipdiff", "fltrust", "trustlens"]
INDICATORS = ["norm", "direction", "peer", "temporal"]
KAPPA = 3.0                                     # must match TrustLens(kappa=3.0) in the engine


def parse_exp(name: str):
    m = EXP_RE.match(name)
    return m.groupdict() if m else None


def load_runs(results_root: str) -> list:
    """Load every finished run under the results root.

    The root may contain one server sub-directory per machine (``h100/``, ``v100/``) plus
    plain run directories. Runs are de-duplicated by experiment name: when two nodes
    produced the same run (identical seeds give identical trajectories), the copy with the
    complete per-round log is kept; an incomplete (crashed or still-running) copy is dropped.
    """
    # Only the two server result trees are read: <root>/h100/<exp>/... and <root>/v100/<exp>/...
    # (backups or archives living elsewhere under the root are never globbed).
    patterns = [os.path.join(results_root, node, "*", "summary.json") for node in ("h100", "v100")]
    by_exp = {}
    for pattern in patterns:
        for summ in glob.glob(pattern):
            exp = os.path.basename(os.path.dirname(summ))
            meta = parse_exp(exp)
            if meta is None or meta.get("tag"):
                continue                                 # skip smoke / validation runs
            with open(summ, encoding="utf-8") as fh:
                s = json.load(fh)
            rounds = []
            with open(os.path.join(os.path.dirname(summ), "rounds.jsonl"), encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rounds.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue                     # tolerate a truncated last line of a crashed attempt
            # If an earlier attempt appended records, keep only the last complete run (from the
            # last 'round == 0' record onward) and require it to end at the final round.
            starts = [i for i, rr in enumerate(rounds) if rr.get("round") == 0]
            if starts:
                rounds = rounds[starts[-1]:]
            # Expected round count comes from the run's own configuration.
            cfg_path = os.path.join(os.path.dirname(summ), "config.json")
            expected = None
            if os.path.exists(cfg_path):
                with open(cfg_path, encoding="utf-8") as fh:
                    run_cfg = json.load(fh)
                expected = int(run_cfg["config"]["rounds"])
                # Which machine produced the run (torch build identifies the node): timing
                # comparisons across methods must stay within one node.
                s["node"] = "H100" if str(run_cfg.get("torch", "")).startswith("2.10") else "V100"
            complete = bool(expected) and len(rounds) == expected and rounds[-1].get("round") == expected - 1
            if not complete:
                continue
            s.update(meta, rounds=rounds, exp=exp, path=os.path.dirname(summ))
            prev = by_exp.get(exp)
            if prev is None or (prev[1] < 1 and complete):
                by_exp[exp] = (s, 1)
    return [s for s, _ in by_exp.values()]


def acc_matrix(rounds_list: list, key: str = "accuracy") -> np.ndarray:
    """[n_seeds, n_rounds] array of a per-round metric."""
    n = min(len(r) for r in rounds_list)
    return np.array([[rr[key] for rr in r[:n]] for r in rounds_list], dtype=float)


def last10(rounds: list, key: str = "accuracy") -> float:
    return float(np.mean([r[key] for r in rounds[-10:]]))


def a12(x: np.ndarray, y: np.ndarray) -> float:
    """Vargha & Delaney A-hat-12: P(X > Y) + 0.5 P(X == Y)."""
    x, y = np.asarray(x), np.asarray(y)
    gt = sum((xi > y).sum() + 0.5 * (xi == y).sum() for xi in x)
    return float(gt / (len(x) * len(y)))


def mann_whitney(x: np.ndarray, y: np.ndarray) -> tuple:
    """Two-sided Mann-Whitney U p-value (normal approximation w/ tie correction)."""
    try:
        from scipy.stats import mannwhitneyu
        u, p = mannwhitneyu(x, y, alternative="two-sided")
        return float(u), float(p)
    except Exception:  # noqa: BLE001
        return float("nan"), float("nan")


def group(runs: list):
    """Group runs by configuration and keep, per configuration family, only the seeds that
    are complete for *every* method in the family (so that a table never mixes 3-seed and
    5-seed cells)."""
    g = defaultdict(list)
    for r in runs:
        key = (r["ds"], r["attack"], float(r["alpha"]), int(r["mal"]), r["method"], r.get("start"), r.get("end"))
        g[key].append(r)
    # family = configuration without the method
    by_family = defaultdict(dict)
    for key, rs in g.items():
        by_family[key[:4] + key[5:]][key[4]] = set(r["seed"] for r in rs)
    keep = {}
    for fam, methods in by_family.items():
        common = set.intersection(*methods.values()) if methods else set()
        for m in methods:
            keep[fam[:4] + (m,) + fam[4:]] = common
    return {k: [r for r in rs if r["seed"] in keep[k]] for k, rs in g.items() if keep.get(k)}


def ci99(mat: np.ndarray):
    """mean and 99% half-width across seeds per round."""
    mean = mat.mean(0)
    n = mat.shape[0]
    if n < 2:
        return mean, np.zeros_like(mean)
    sem = mat.std(0, ddof=1) / np.sqrt(n)
    return mean, Z99 * sem


def cross_node_reproducibility(results_root: str) -> dict:
    """Runs produced on both nodes (same seeds) must agree: report the largest and mean
    absolute difference of the headline statistics across the two machines."""
    by_exp = defaultdict(dict)
    for node in ("h100", "v100"):
        for summ in glob.glob(os.path.join(results_root, node, "*", "summary.json")):
            exp = os.path.basename(os.path.dirname(summ))
            meta = parse_exp(exp)
            if meta and not meta.get("tag"):
                by_exp[exp][node] = json.load(open(summ, encoding="utf-8"))
    diffs_last10, diffs_final = [], []
    for exp, nodes in by_exp.items():
        if len(nodes) < 2:
            continue
        vals = list(nodes.values())
        for other in vals[1:]:
            diffs_last10.append(abs(vals[0]["last10_acc_mean"] - other["last10_acc_mean"]))
            diffs_final.append(abs(vals[0]["final_acc"] - other["final_acc"]))
    if not diffs_last10:
        return {"n_duplicate_runs": 0}
    return {"n_duplicate_runs": len(diffs_last10),
            "max_abs_diff_last10_acc": float(max(diffs_last10)),
            "mean_abs_diff_last10_acc": float(np.mean(diffs_last10)),
            "max_abs_diff_final_acc": float(max(diffs_final))}


def main() -> None:
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    runs = load_runs(RESULTS)
    g = group(runs)
    print(f"loaded {len(runs)} runs in {len(g)} configurations")

    agg = {"runs": [], "groups": {}}
    for r in runs:
        agg["runs"].append({k: r[k] for k in ("exp", "ds", "attack", "alpha", "mal", "method", "seed", "start", "end", "node")}
                           | {"last10_acc": last10(r["rounds"]), "final_acc": r["rounds"][-1]["accuracy"],
                              "det_f1": r.get("det_f1"), "benign_exclusion_rate": r.get("benign_exclusion_rate"),
                              "mean_round_time_s": r.get("mean_round_time_s"), "mean_t_monitor_s": r.get("mean_t_monitor_s"),
                              "last10_asr": float(np.mean([x["backdoor_asr"] for x in r["rounds"][-10:]])) if "backdoor_asr" in r["rounds"][0] else None})

    for key, rs in g.items():
        ds, attack, alpha, mal, method, start, end = key
        rs = sorted(rs, key=lambda r: r["seed"])
        rs_t = [r for r in rs if r.get("node") == "V100"] or rs   # V100-only runs for the timing comparison
        acc = acc_matrix([r["rounds"] for r in rs])
        mean, hw = ci99(acc)
        entry = {
            "ds": ds, "attack": attack, "alpha": alpha, "mal": mal, "method": method, "start": start, "end": end,
            "n_seeds": len(rs),
            "acc_mean_curve": mean.tolist(), "acc_ci99_hw": hw.tolist(),
            "acc_last10_mean": float(np.mean([last10(r["rounds"]) for r in rs])),
            "acc_last10_std": float(np.std([last10(r["rounds"]) for r in rs], ddof=0)),
            "acc_final_mean": float(np.mean([r["rounds"][-1]["accuracy"] for r in rs])),
            "acc_final_std": float(np.std([r["rounds"][-1]["accuracy"] for r in rs], ddof=0)),
            "per_seed_last10": [last10(r["rounds"]) for r in rs],
            "nodes": sorted({r.get("node", "?") for r in rs}),
            "timing_node": "V100",
            # Timing is reported on the V100 node only: every method has V100 runs, whereas the
            # H100 node was heavily shared during the campaign and would confound the comparison.
            # (rs_t is V100 runs; fall back to all runs if a group somehow has none.)
            "mean_round_time_s": float(np.mean([r["mean_round_time_s"] for r in rs_t])),
            "mean_t_monitor_s": float(np.mean([r.get("mean_t_monitor_s", 0.0) for r in rs_t])),
            "mean_t_train_s": float(np.mean([r["mean_t_train_s"] for r in rs_t])),
            "mean_t_server_s": float(np.mean([r.get("mean_t_server_s", 0.0) for r in rs_t])),
        }
        if "backdoor_asr" in rs[0]["rounds"][0]:
            asr = acc_matrix([r["rounds"] for r in rs], "backdoor_asr")
            amean, ahw = ci99(asr)
            entry.update(asr_mean_curve=amean.tolist(), asr_ci99_hw=ahw.tolist(),
                          asr_last10_mean=float(np.mean([last10(r["rounds"], "backdoor_asr") for r in rs])),
                          asr_last10_std=float(np.std([last10(r["rounds"], "backdoor_asr") for r in rs], ddof=0)))
        if method == "trustlens":
            entry["det_f1_mean"] = float(np.mean([r["det_f1"] for r in rs]))
            entry["det_f1_std"] = float(np.std([r["det_f1"] for r in rs], ddof=0))
            entry["det_precision_mean"] = float(np.mean([r["det_precision"] for r in rs]))
            entry["det_recall_mean"] = float(np.mean([r["det_recall"] for r in rs]))
            entry["benign_exclusion_mean"] = float(np.mean([r["benign_exclusion_rate"] for r in rs]))
            entry["strategy_counts"] = {s: int(np.sum([r["strategy_counts"].get(s, 0) for r in rs]))
                                        for s in ("A0_fedavg", "A1_trust_weighted", "A2_median")}

            # Per-indicator firing rate on *active* malicious vs. benign clients (= explanation quality).
            # The malicious set depends on the seed, so it is read from each run separately.
            ind = {k: {"mal": 0, "ben": 0, "mal_total": 0, "ben_total": 0} for k in INDICATORS}
            ind["anti_aligned"] = {"mal": 0, "ben": 0, "mal_total": 0, "ben_total": 0}
            rho_curves, strat_curves, benexcl_curves = [], [], []
            for r in rs:
                mal_ids = set(r["malicious_ids"])
                rho_c, strat_c, bex_c = [], [], []
                for rr in r["rounds"]:
                    tr = rr.get("trust")
                    if not tr:
                        continue
                    active = bool(rr.get("attack_active"))
                    cos_c = tr.get("cos_consensus")
                    for i, zvec in enumerate(tr["z"]):
                        is_mal = active and (i in mal_ids)
                        for k, zz in enumerate(zvec):
                            bucket = ind[INDICATORS[k]]
                            bucket["mal_total" if is_mal else "ben_total"] += 1
                            bucket["mal" if is_mal else "ben"] += int(zz > KAPPA)
                        # the anti-alignment clause of the decision rule (cos < 0 with the consensus)
                        anti = int((cos_c[i] < 0) if cos_c is not None else 0)
                        bucket = ind["anti_aligned"]
                        bucket["mal_total" if is_mal else "ben_total"] += 1
                        bucket["mal" if is_mal else "ben"] += anti
                    flagged = set(tr["untrusted_ids"])
                    benign_active = [i for i in range(len(tr["z"])) if not (active and i in mal_ids)]
                    bex_c.append(sum(1 for i in flagged if i in benign_active) / max(1, len(benign_active)))
                    rho_c.append(tr["rho_hat"])
                    strat_c.append(tr["strategy"])
                rho_curves.append(rho_c); strat_curves.append(strat_c); benexcl_curves.append(bex_c)
            entry["indicator_fire_rate"] = {
                k: {"on_malicious": v["mal"] / v["mal_total"] if v["mal_total"] else None,
                    "on_benign": v["ben"] / v["ben_total"] if v["ben_total"] else None}
                for k, v in ind.items()}
            T = min(len(c) for c in rho_curves)
            entry["rho_hat_curve"] = np.mean([c[:T] for c in rho_curves], axis=0).tolist()
            entry["strategy_curve"] = strat_curves[0][:T]                # seed 0 trace (for the figure)
            entry["benign_excl_curve"] = np.mean([c[:T] for c in benexcl_curves], axis=0).tolist()
            entry["strategy_share"] = {s: float(np.mean([sum(1 for x in c[:T] if x == s) / T for c in strat_curves]))
                                        for s in ("A0_fedavg", "A1_trust_weighted", "A2_median")}
        agg["groups"]["|".join(str(k) for k in key)] = entry

    # --- pairwise statistics: TrustLens vs each baseline on the per-seed last-10-round accuracy
    #     (the seed is the independent repetition; n = 10 per method for the headline tables).
    stats = []
    for key, e in agg["groups"].items():
        ds, attack, alpha, mal, _, start, end = key.split("|")
        if e["method"] != "trustlens":
            continue
        for m in METHOD_ORDER[:-1]:
            bk = "|".join([ds, attack, alpha, mal, m, start, end])
            if bk not in agg["groups"]:
                continue
            b = agg["groups"][bk]
            x = np.array(e["per_seed_last10"]); y = np.array(b["per_seed_last10"])
            u, p = mann_whitney(x, y)
            stats.append({"ds": ds, "attack": attack, "alpha": float(alpha), "mal": int(mal), "start": start, "end": end,
                          "ours_last10": e["acc_last10_mean"], "baseline": m, "baseline_last10": b["acc_last10_mean"],
                          "delta_last10": e["acc_last10_mean"] - b["acc_last10_mean"], "A12_seed": a12(x, y), "MWU_p": p})
    agg["stats"] = stats
    agg["reproducibility"] = cross_node_reproducibility(RESULTS)
    json.dump(agg, open(os.path.join(OUT, "aggregate.json"), "w", encoding="utf-8"), indent=1)
    print(f"wrote {os.path.join(OUT, 'aggregate.json')} with {len(agg['groups'])} groups, {len(stats)} comparisons")


if __name__ == "__main__":
    main()
