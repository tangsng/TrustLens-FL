"""Generate all paper figures from analysis/aggregate.json (real experiment data only).

Figures (vector PDF, colour-blind-safe palette):
  fig_rq1_accuracy.pdf   -- RQ1: accuracy curves per attack (mean +- 99% CI over seeds)
  fig_rq1_asr.pdf        -- RQ1: backdoor attack success rate under DBA
  fig_rq2_dynamic.pdf    -- RQ2: accuracy under attacks that appear/disappear (window shaded)
  fig_rq3_indicators.pdf -- RQ3: per-indicator firing rate on malicious vs benign clients
  fig_rq3_trace.pdf      -- RQ3: decision trace (rho_hat + selected strategy) in the dynamic scenario
  fig_rq3_benign.pdf     -- RQ3: benign exclusion rate over rounds
  fig_overhead.pdf       -- RQ4: per-round time breakdown
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(HERE, "..", "analysis")
FIGDIR = os.path.join(HERE, "..", "..", "paper", "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "figure.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
LABEL = {"fedavg": "FedAvg", "fedprox": "FedProx", "krum": "Krum", "multikrum": "Multi-Krum",
         "median": "Median", "clipdiff": "Clip-GD", "fltrust": "FLTrust", "trustlens": "TrustLens-FL"}
# Okabe-Ito colour-blind-safe palette; ours is a thick crimson line (never black, never shared).
STYLE = {
    "fedavg": dict(color="#0072B2", lw=1.0, ls="-"),
    "fedprox": dict(color="#56B4E9", lw=0.9, ls="--"),
    "krum": dict(color="#E69F00", lw=0.9, ls="-."),
    "multikrum": dict(color="#D55E00", lw=1.0, ls="-"),
    "median": dict(color="#009E73", lw=1.1, ls="-"),
    "clipdiff": dict(color="#CC79A7", lw=0.9, ls="--"),
    "fltrust": dict(color="#56B4E9", lw=1.0, ls=":"),
    "trustlens": dict(color="#D62728", lw=1.8, ls="-"),
}
LINE_METHODS = ["fedavg", "krum", "multikrum", "median", "clipdiff", "fltrust", "trustlens"]
ATTACK_TITLE = {"label_flip": "(a) Label-flip (20% malicious)", "sign_flip": "(b) Sign-flip (20% malicious)",
                "dba": "(c) DBA backdoor (20% malicious)"}


def load():
    return json.load(open(os.path.join(ANALYSIS, "aggregate.json"), encoding="utf-8"))


def key(ds, attack, alpha, mal, method, start="None", end="None"):
    return f"{ds}|{attack}|{alpha}|{mal}|{method}|{start}|{end}"


def find_groups(agg, ds, attack, alpha=None, mal=None, method="trustlens", start=None, end=None):
    out = []
    for k, e in agg["groups"].items():
        if e["ds"] == ds and e["attack"] == attack and e["method"] == method \
                and (alpha is None or abs(e["alpha"] - alpha) < 1e-9) and (mal is None or e["mal"] == mal) \
                and str(e["start"]) == str(start) and str(e["end"]) == str(end):
            out.append((k, e))
    return out


def shared_legend(fig, axes, ncol=4):
    """One legend for all panels, placed below the figure (never overlaps the curves)."""
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.10, 1, 1))



def save(fig, name):
    """Write a figure without the creation/modification timestamps that matplotlib would
    embed by default, so that regenerating the figures from the same data gives byte-identical PDFs."""
    fig.savefig(os.path.join(FIGDIR, name), bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})

def curve(ax, e, label=None, method="fedavg", band=True):
    m = np.array(e["acc_mean_curve"]); hw = np.array(e["acc_ci99_hw"])
    x = np.arange(len(m))
    st = STYLE[method]
    ax.plot(x, 100 * m, label=label, **st)
    if band and method == "trustlens":
        ax.fill_between(x, 100 * (m - hw), 100 * (m + hw), color=st["color"], alpha=0.12, lw=0)


def fig_rq1_accuracy(agg, ds="cifar10", alpha=0.5, mal=20):
    attacks = ["label_flip", "sign_flip", "dba"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    for ax, atk in zip(axes, attacks):
        for method in LINE_METHODS:
            g = find_groups(agg, ds, atk, alpha, mal, method, None, None)
            if g:
                curve(ax, g[0][1], LABEL[method] if ax is axes[0] else None, method)
        ax.set_title(ATTACK_TITLE[atk])
        ax.set_xlabel("Communication round")
        ax.set_xlim(0, 49)
    axes[0].set_ylabel("Global model accuracy (%)")
    shared_legend(fig, axes, ncol=4)
    save(fig, "fig_rq1_accuracy.pdf")
    plt.close(fig)


def fig_rq1_asr(agg, ds="cifar10", alpha=0.5, mal=20):
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for method in LINE_METHODS:
        g = find_groups(agg, ds, "dba", alpha, mal, method, None, None)
        if g and "asr_mean_curve" in g[0][1]:
            e = g[0][1]
            m = np.array(e["asr_mean_curve"])
            ax.plot(np.arange(len(m)), 100 * m, label=LABEL[method], **STYLE[method])
    ax.set_xlabel("Communication round"); ax.set_ylabel("Backdoor ASR (%)")
    ax.set_xlim(0, 49); ax.set_ylim(-2, 102)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.26))
    fig.subplots_adjust(bottom=0.30)
    save(fig, "fig_rq1_asr.pdf")
    plt.close(fig)


def fig_rq2_dynamic(agg, ds="cifar10", alpha=0.5, mal=20, start=20, end=35):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    for ax, atk in zip(axes, ["sign_flip", "dba"]):
        ax.axvspan(start, end - 1, color="#999999", alpha=0.18, lw=0)
        ax.text((start + end - 1) / 2, 1.02, "attack window", ha="center", va="bottom", fontsize=7,
                color="#444", transform=ax.get_xaxis_transform())
        for method in ["fedavg", "median", "clipdiff", "fltrust", "trustlens"]:
            g = find_groups(agg, ds, atk, alpha, mal, method, start, end)
            if g:
                curve(ax, g[0][1], LABEL[method] if ax is axes[0] else None, method)
        ax.set_title("(a) Sign-flip" if atk == "sign_flip" else "(b) DBA backdoor", pad=12)
        ax.set_xlabel("Communication round"); ax.set_xlim(0, 49)
    axes[0].set_ylabel("Global model accuracy (%)")
    shared_legend(fig, axes, ncol=5)
    save(fig, "fig_rq2_dynamic.pdf")
    plt.close(fig)


def fig_rq3_indicators(agg, ds="cifar10", alpha=0.5, mal=20):
    attacks = ["label_flip", "sign_flip", "dba"]
    keys = ["norm", "direction", "peer", "temporal", "anti_aligned"]
    names = ["I1 norm", "I2 direction", "I3 peer", "I4 temporal", "Anti-aligned"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.2), sharey=True)
    for ax, atk in zip(axes, attacks):
        g = find_groups(agg, ds, atk, alpha, mal, "trustlens", None, None)
        if not g:
            continue
        fr = g[0][1]["indicator_fire_rate"]
        mal_rates = [fr.get(n, {}).get("on_malicious") or 0 for n in keys]
        ben_rates = [fr.get(n, {}).get("on_benign") or 0 for n in keys]
        x = np.arange(len(keys)); w = 0.38
        ax.bar(x - w / 2, 100 * np.array(mal_rates), w, color="#D55E00", label="Active malicious")
        ax.bar(x + w / 2, 100 * np.array(ben_rates), w, color="#0072B2", label="Benign")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=20)
        ax.set_title(ATTACK_TITLE[atk].split("(")[0] if False else ATTACK_TITLE[atk])
    axes[0].set_ylabel("Indicator firing rate (%)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig_rq3_indicators.pdf")
    plt.close(fig)


def fig_rq3_trace(agg, ds="cifar10", alpha=0.5, mal=20, start=20, end=35):
    g = find_groups(agg, ds, "sign_flip", alpha, mal, "trustlens", start, end)
    if not g:
        return
    e = g[0][1]
    rho = np.array(e["rho_hat_curve"])
    code = {"A0_fedavg": 0, "A1_trust_weighted": 1, "A2_median": 2}
    strat = np.array([code.get(s, 0) for s in e["strategy_curve"]])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.6, 2.8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax1.axvspan(start, end - 1, color="#999999", alpha=0.18, lw=0)
    ax1.plot(np.arange(len(rho)), rho, color="#000000", lw=1.4, label=r"$\hat{\rho}$ (estimated untrusted fraction)")
    ax1.axhline(0.05, color="#0072B2", lw=0.8, ls="--", label=r"$\tau_{\mathrm{low}}=0.05$")
    ax1.axhline(0.40, color="#D55E00", lw=0.8, ls="--", label=r"$\tau_{\mathrm{high}}=0.40$")
    ax1.set_ylabel(r"$\hat{\rho}$"); ax1.set_ylim(-0.02, 0.72)
    colors = {0: "#0072B2", 1: "#009E73", 2: "#D55E00"}
    for t, s in enumerate(strat):
        ax2.add_patch(plt.Rectangle((t - 0.5, 0), 1, 1, color=colors[int(s)], lw=0))
    ax2.set_yticks([0.5]); ax2.set_yticklabels(["Strategy"]); ax2.set_ylim(0, 1)
    ax2.set_xlabel("Communication round"); ax2.set_xlim(-0.5, len(strat) - 0.5); ax2.grid(False)
    from matplotlib.patches import Patch
    h, l = ax1.get_legend_handles_labels()
    ax1.legend(handles=h + [Patch(color=colors[0], label="A0 FedAvg"), Patch(color=colors[1], label="A1 trust-weighted"),
                            Patch(color=colors[2], label="A2 median")],
               labels=l + ["A0 FedAvg", "A1 trust-weighted", "A2 median"],
               frameon=False, ncol=2, loc="upper left", fontsize=6.5, bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout()
    save(fig, "fig_rq3_trace.pdf")
    plt.close(fig)


def fig_rq3_benign(agg, ds="cifar10", alpha=0.5, mal=20):
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for atk, c in [("label_flip", "#0072B2"), ("sign_flip", "#009E73"), ("dba", "#D55E00")]:
        g = find_groups(agg, ds, atk, alpha, mal, "trustlens", None, None)
        if g:
            ax.plot(np.arange(len(g[0][1]["benign_excl_curve"])), 100 * np.array(g[0][1]["benign_excl_curve"]), color=c, lw=1.1, label=atk.replace("_", " "))
    ax.set_xlabel("Communication round"); ax.set_ylabel("Benign clients flagged (%)")
    ax.legend(frameon=False); ax.set_xlim(0, 49)
    fig.tight_layout()
    save(fig, "fig_rq3_benign.pdf")
    plt.close(fig)


def fig_overhead(agg, ds="cifar10", alpha=0.5, mal=20):
    methods = ["fedavg", "fedprox", "krum", "median", "clipdiff", "fltrust", "trustlens"]
    train, server, monitor, other = [], [], [], []
    for method in methods:
        g = find_groups(agg, ds, "sign_flip", alpha, mal, method, None, None)
        if not g:
            g = find_groups(agg, ds, "none", alpha, 0, method, None, None)
        e = g[0][1]
        tr, sv, mo = e["mean_t_train_s"], e["mean_t_server_s"], e["mean_t_monitor_s"]
        train.append(tr); server.append(sv); monitor.append(mo)
        other.append(max(0.0, e["mean_round_time_s"] - tr - sv - mo))    # aggregate + evaluate
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    x = np.arange(len(methods)); bottom = np.zeros(len(methods))
    for vals, c, lab in zip([train, server, monitor, other], ["#0072B2", "#56B4E9", "#D55E00", "#BBBBBB"],
                            ["local training", "FLTrust server update", "trust monitoring (ours)", "aggregate + evaluate"]):
        vals = np.array(vals)
        ax.bar(x, vals, 0.6, bottom=bottom, color=c, label=lab)
        bottom += vals
    ax.set_xticks(x); ax.set_xticklabels([LABEL[m] for m in methods], rotation=20, fontsize=6.5)
    ax.set_ylabel("Per-round wall time (s)")
    ax.legend(frameon=False, ncol=2, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 1.28))
    fig.subplots_adjust(top=0.72)
    save(fig, "fig_overhead.pdf")
    plt.close(fig)


def main():
    agg = load()
    fig_rq1_accuracy(agg); fig_rq1_asr(agg); fig_rq2_dynamic(agg)
    fig_rq3_indicators(agg); fig_rq3_trace(agg); fig_rq3_benign(agg); fig_overhead(agg)
    print("figures written to", FIGDIR, ":", sorted(os.listdir(FIGDIR)))


if __name__ == "__main__":
    main()
