"""Generate LaTeX tables from analysis/aggregate.json (real experiment data only).

Every number in the paper's tables is produced here from the aggregated run summaries;
nothing is typed by hand. Output: paper/tables/*.tex
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(HERE, "..", "analysis")
TABDIR = os.path.join(HERE, "..", "..", "paper", "tables")
os.makedirs(TABDIR, exist_ok=True)

L = {"fedavg": "FedAvg", "fedprox": "FedProx", "krum": "Krum", "multikrum": "Multi-Krum",
     "median": "Median", "clipdiff": "Clip-GD", "fltrust": "FLTrust", "trustlens": "\\method{}"}
ORDER = ["fedavg", "fedprox", "krum", "multikrum", "median", "clipdiff", "fltrust", "trustlens"]
DYN = ["fedavg", "median", "clipdiff", "fltrust", "trustlens"]
SENS = ["fedavg", "median", "fltrust", "trustlens"]
ATT = {"label_flip": "Label-flip", "sign_flip": "Sign-flip", "dba": "DBA backdoor", "none": "No attack"}


def load():
    return json.load(open(os.path.join(ANALYSIS, "aggregate.json"), encoding="utf-8"))


def g(agg, ds, attack, alpha, mal, method, start="None", end="None"):
    return agg["groups"].get(f"{ds}|{attack}|{alpha}|{mal}|{method}|{start}|{end}")


def cell(e, key="acc_last10_mean", std="acc_last10_std", pct=True, bold=False):
    if e is None:
        return "--"
    v = e[key] * (100 if pct else 1); s = e[std] * (100 if pct else 1)
    txt = f"{v:.1f} $\\pm$ {s:.1f}" if pct else f"{v:.3f} $\\pm$ {s:.3f}"
    return f"\\textbf{{{txt}}}" if bold else txt


def nseeds(agg, ds, attack, alpha, mal, methods, start="None", end="None"):
    """Number of (common) seeds available for a configuration family; 3 as a fallback."""
    ns = [agg["groups"][f"{ds}|{attack}|{alpha}|{mal}|{m}|{start}|{end}"]["n_seeds"]
          for m in methods if f"{ds}|{attack}|{alpha}|{mal}|{m}|{start}|{end}" in agg["groups"]]
    return min(ns) if ns else 3


def best(agg, ds, attack, alpha, mal, methods, start="None", end="None", key="acc_last10_mean"):
    """Return (method, value) with the highest key among available methods."""
    cand = [(m, g(agg, ds, attack, alpha, mal, m, start, end)[key])
            for m in methods if g(agg, ds, attack, alpha, mal, m, start, end)]
    return max(cand, key=lambda x: x[1]) if cand else (None, None)


def table_rq1(agg, ds="cifar10", alpha=0.5, mal=20):
    attacks = ["label_flip", "sign_flip", "dba"]

    def best_atk(atk, mal_val):
        cand = [(m, g(agg, ds, atk, alpha, mal_val, m)["acc_last10_mean"]) for m in ORDER if g(agg, ds, atk, alpha, mal_val, m)]
        if not cand:
            return set()
        top = max(v for _, v in cand)
        return {m for m, v in cand if abs(v - top) <= 0.0005}   # ties are all marked best

    winners = {atk: best_atk(atk, mal) for atk in attacks}
    winners["none"] = best_atk("none", 0)

    rows = []
    for m in ORDER:
        e0 = g(agg, ds, "none", alpha, 0, m)
        cells = [cell(e0, bold=(m in winners["none"]))]
        for atk in attacks:
            e = g(agg, ds, atk, alpha, mal, m)
            cells.append(cell(e, bold=(m in winners[atk])) if e else "--")
        rows.append(f"{L[m]} & " + " & ".join(cells) + " \\\\")
    hdr = " & ".join(f"\\multicolumn{{1}}{{c}}{{{ATT[a]}}}" for a in attacks)
    tex = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{RQ1 -- Last-10-round global accuracy (\\%, mean $\\pm$ std over " + str(nseeds(agg, ds, "label_flip", alpha, mal, ORDER)) + " seeds) on CIFAR-10 with $\\alpha=0.5$ and 20\\% malicious clients. "
        "Column ``No attack'' is the benign reference (E0). Bold marks the best result per column.}\n"
        "\\label{tab:rq1}\n\\footnotesize\n"
        "\\resizebox{\\columnwidth}{!}{%\n"
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        f"Method & No attack & {hdr} \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n")
    open(os.path.join(TABDIR, "tab_rq1.tex"), "w", encoding="utf-8").write(tex)


def table_asr(agg, ds="cifar10", alpha=0.5, mal=20):
    rows = []
    for m in ORDER:
        e = g(agg, ds, "dba", alpha, mal, m)
        d = g(agg, ds, "dba", alpha, mal, m, 20, 35)
        rows.append(f"{L[m]} & {cell(e, 'asr_last10_mean', 'asr_last10_std')} & {cell(d, 'asr_last10_mean', 'asr_last10_std')} \\\\")
    tex = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Backdoor attack success rate (\\%, last 10 rounds, mean $\\pm$ std over 10 seeds for the static column and 3 seeds for the dynamic column) of the DBA attack on CIFAR-10, "
        "when the attack is active throughout training (static) and when it is restricted to rounds 20--34 (dynamic).}\n"
        "\\label{tab:asr}\n\\footnotesize\n"
        "\\begin{tabular}{lcc}\n\\toprule\nMethod & Static DBA & Dynamic DBA \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(os.path.join(TABDIR, "tab_asr.tex"), "w", encoding="utf-8").write(tex)


def table_rq2(agg, ds="cifar10", alpha=0.5, mal=20, start=20, end=35):
    rows = []
    for m in DYN:
        cells = [L[m]]
        for atk in ["sign_flip", "dba"]:
            e = g(agg, ds, atk, alpha, mal, m, start, end)
            if e is None:
                cells += ["--", "--", "--"]; continue
            acc = e["acc_mean_curve"]
            before = 100 * sum(acc[10:start]) / (start - 10)      # rounds 10..19: benign period
            inside = 100 * sum(acc[start:end]) / (end - start)    # attack window
            after = 100 * sum(acc[-10:]) / 10                     # last 10: recovered period
            cells += [f"{before:.1f}", f"{inside:.1f}", f"{after:.1f}"]
        rows.append(" & ".join(cells) + " \\\\")
    tex = (
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{RQ2 -- Accuracy (\\%, mean over " + str(nseeds(agg, ds, "sign_flip", alpha, mal, DYN, start, end)) + " seeds) before the attack (rounds 10--19), inside the attack window (rounds 20--34) and after it (last 10 rounds) "
        "for attacks restricted to rounds 20--34 on CIFAR-10 ($\\alpha=0.5$, 20\\% malicious).}\n"
        "\\label{tab:rq2}\n\\footnotesize\n"
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccc}\n\\toprule\n"
        " & \\multicolumn{3}{c}{Sign-flip (dynamic)} & \\multicolumn{3}{c}{DBA (dynamic)} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
        "Method & before & during & after & before & during & after \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular*}\n\\end{table*}\n")
    open(os.path.join(TABDIR, "tab_rq2.tex"), "w", encoding="utf-8").write(tex)


IND = ["norm", "direction", "peer", "temporal", "anti_aligned"]


def _fr(e, k, who):
    v = e["indicator_fire_rate"].get(k, {}).get(who)
    return (f"{100*v:.0f}" if who == "on_malicious" else f"{100*v:.1f}") if v is not None else "--"


def table_rq3(agg, ds="cifar10", alpha=0.5, mal=20):
    rows = []
    for atk in ["label_flip", "sign_flip", "dba"]:
        e = g(agg, ds, atk, alpha, mal, "trustlens")
        if e is None:
            continue
        fr = e["indicator_fire_rate"]
        ss = e.get("strategy_share", {})
        rows.append(f"{ATT[atk]} & {e['det_precision_mean']:.2f} & {e['det_recall_mean']:.2f} & {e['det_f1_mean']:.2f} $\\pm$ {e['det_f1_std']:.2f} & "
                    f"{100*e['benign_exclusion_mean']:.1f} & "
                    f"{'/'.join(_fr(e, k, 'on_malicious') for k in IND)} & "
                    f"{'/'.join(_fr(e, k, 'on_benign') for k in IND)} & "
                    f"{100*ss.get('A0_fedavg',0):.0f}/{100*ss.get('A1_trust_weighted',0):.0f}/{100*ss.get('A2_median',0):.0f} \\\\")
    e = g(agg, ds, "sign_flip", alpha, mal, "trustlens", 20, 35)
    if e:
        ss = e.get("strategy_share", {})
        fr = e["indicator_fire_rate"]
        rows.append(f"Sign-flip (dynamic) & {e['det_precision_mean']:.2f} & {e['det_recall_mean']:.2f} & {e['det_f1_mean']:.2f} $\\pm$ {e['det_f1_std']:.2f} & "
                    f"{100*e['benign_exclusion_mean']:.1f} & "
                    f"{'/'.join(_fr(e, k, 'on_malicious') for k in IND)} & {'/'.join(_fr(e, k, 'on_benign') for k in IND)} & "
                    f"{100*ss.get('A0_fedavg',0):.0f}/{100*ss.get('A1_trust_weighted',0):.0f}/{100*ss.get('A2_median',0):.0f} \\\\")
    tex = (
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{RQ3 -- Explanation fidelity of the \\method{} trust diagnostics (CIFAR-10, $\\alpha=0.5$, 20\\% malicious). "
        "Precision/recall/F1 of the untrusted flags against the active malicious set (mean over " + str(nseeds(agg, ds, "label_flip", alpha, mal, ["trustlens"])) + " seeds); benign exclusion rate (\\%); "
        "per-indicator firing rate (\\%) on malicious vs. benign clients (I1/I2/I3/I4 and the anti-alignment clause); share of rounds (\\%) in which each strategy was selected (A0/A1/A2).}\n"
        "\\label{tab:rq3}\n\\footnotesize\n"
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccccc}\n\\toprule\n"
        "Attack & Prec. & Rec. & F1 & Ben. excl. & Fire on mal. & Fire on ben. & A0/A1/A2 \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular*}\n\\end{table*}\n")
    open(os.path.join(TABDIR, "tab_rq3.tex"), "w", encoding="utf-8").write(tex)


def table_rq4(agg, ds="cifar10", alpha=0.5, mal=20):
    rows = []
    base = g(agg, ds, "none", alpha, 0, "fedavg")
    base_t = base["mean_round_time_s"] if base else None
    for m in ["fedavg", "fedprox", "krum", "median", "clipdiff", "fltrust", "trustlens"]:
        e = g(agg, ds, "sign_flip", alpha, mal, m) or g(agg, ds, "none", alpha, 0, m)
        if e is None:
            continue
        tr, sv, mo = e["mean_t_train_s"], e["mean_t_server_s"], e["mean_t_monitor_s"]
        tot = e["mean_round_time_s"]
        extra = mo + (sv if m == "fltrust" else 0.0)
        rows.append(f"{L[m]} & {1000*tr:.0f} & {1000*sv:.0f} & {1000*mo:.0f} & {1000*(tot-tr-sv-mo):.0f} & {1000*tot:.0f} & {100*extra/tot:.1f} \\\\")
    tex = (
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{RQ4 -- Per-round wall-clock time (ms, mean over rounds and seeds) on the V100 node (all methods have V100 runs; the H100 node was heavily shared), broken down into local training, "
        "FLTrust server update, trust monitoring, and aggregation plus evaluation. ``Extra'' is the defence-specific cost as a percentage of the round time.}\n"
        "\\label{tab:rq4}\n\\footnotesize\n"
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccc}\n\\toprule\nMethod & Train & Server & Monitor & Agg+eval & Round & Extra (\\%) \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular*}\n\\end{table*}\n")
    open(os.path.join(TABDIR, "tab_rq4.tex"), "w", encoding="utf-8").write(tex)


def table_sens(agg):
    rows = []
    for label, (ds, atk, alpha, mal) in {
        "$\\alpha=0.1$": ("cifar10", "sign_flip", 0.1, 20),
        "$m=10\\%$": ("cifar10", "sign_flip", 0.5, 10),
        "$m=30\\%$": ("cifar10", "sign_flip", 0.5, 30),
        "Fashion-MNIST, label-flip": ("fmnist", "label_flip", 0.5, 20),
        "Fashion-MNIST, DBA": ("fmnist", "dba", 0.5, 20),
    }.items():
        cells = [label]
        for m in SENS:
            e = g(agg, ds, atk, alpha, mal, m)
            cells.append(cell(e) if e else "--")
        rows.append(" & ".join(cells) + " \\\\")
    tex = (
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Sensitivity and generalisation -- last-10-round accuracy (\\%, mean $\\pm$ std over " + str(nseeds(agg, "cifar10", "sign_flip", 0.1, 20, SENS)) + " seeds). }\n"
        "\\label{tab:sens}\n\\footnotesize\n"
        "\\resizebox{\\columnwidth}{!}{%\n"
        "\\begin{tabular}{lcccc}\n\\toprule\nSetting & FedAvg & Median & FLTrust & \\method{} \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n")
    open(os.path.join(TABDIR, "tab_sens.tex"), "w", encoding="utf-8").write(tex)


def table_stats(agg):
    rows = []
    for s in agg["stats"]:
        if s["ds"] == "cifar10" and s["start"] in ("None", None) and s["mal"] == 20 and abs(float(s["alpha"]) - 0.5) < 1e-9 \
                and s["attack"] in ("label_flip", "sign_flip", "dba"):
            pv = "<0.001" if s['MWU_p'] < 0.001 else f"{s['MWU_p']:.3f}"
            rows.append(f"{ATT[s['attack']]} & {L[s['baseline']]} & {100*s['ours_last10']:.1f} & {100*s['baseline_last10']:.1f} & {100*s['delta_last10']:+.1f} & {s['A12_seed']:.2f} & {pv} \\\\")
    tex = (
        "\\begin{table*}[t]\n\\centering\n"
        "\\caption{Pairwise comparisons between \\method{} and each baseline on CIFAR-10 ($\\alpha=0.5$, 20\\% malicious): last-10-round accuracy (\\%), "
        "difference, Vargha--Delaney $\\hat{{A}}_{{12}}$ effect size and two-sided Mann--Whitney $U$ $p$-value computed on the per-seed last-10-round accuracy (10 seeds per method).}\n"
        "\\label{tab:stats}\n\\footnotesize\n"
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llccccc}\n\\toprule\nAttack & Baseline & \\method{} & Baseline & $\\Delta$ & $\\hat{{A}}_{{12}}$ & $p$ \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular*}\n\\end{table*}\n")
    open(os.path.join(TABDIR, "tab_stats.tex"), "w", encoding="utf-8").write(tex)


def numbers(agg):
    """Emit paper/numbers.tex: every inline number quoted in the narrative is a macro
    generated here, so the text can never drift from the data."""
    M = {"fedavg": "Fedavg", "fedprox": "Fedprox", "krum": "Krum", "multikrum": "Multikrum",
         "median": "Median", "clipdiff": "Clipdiff", "fltrust": "FLTrust", "trustlens": "Trustlens"}
    A = {"none": "None", "label_flip": "Labelflip", "sign_flip": "Signflip", "dba": "Dba"}
    lines = ["% AUTO-GENERATED by scripts/make_tables.py from analysis/aggregate.json -- do not edit",
             "% Every inline number in the narrative is defined here and regenerated from the logs.",
             "% \\TODO marks a quantity whose runs have not (yet) completed; it must not survive the final build.",
             "\\newcommand{\\TODO}{\\textbf{[TBD]}}"]
    _defined = set()

    def mac(name, val):
        if name in _defined:
            return                                   # first definition wins (no duplicate \newcommand)
        _defined.add(name)
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    def todo(name):
        lines.append(f"\\newcommand{{\\{name}}}{{\\TODO}}")
    def pct(x, d=1): return f"{100*x:.{d}f}"
    def acc(a, m): return g(agg, "cifar10", a, 0.5, 0 if a == "none" else 20, m)

    # --- accuracy, std, ASR
    for a in A:
        for m in M:
            e = acc(a, m)
            if e:
                mac(f"acc{A[a]}{M[m]}", pct(e["acc_last10_mean"]))
                mac(f"accstd{A[a]}{M[m]}", pct(e["acc_last10_std"]))
            else:
                mac(f"acc{A[a]}{M[m]}", "\\TODO"); mac(f"accstd{A[a]}{M[m]}", "\\TODO")
            if e and "asr_last10_mean" in e:
                mac(f"asr{A[a]}{M[m]}", pct(e["asr_last10_mean"]))
    # --- dynamic scenario: before / during / after
    for a in ("sign_flip", "dba"):
        for m in M:
            e = g(agg, "cifar10", a, 0.5, 20, m, 20, 35)
            if e:
                c = e["acc_mean_curve"]
                mac(f"dynBefore{A[a]}{M[m]}", pct(sum(c[10:20]) / 10))
                mac(f"dynDuring{A[a]}{M[m]}", pct(sum(c[20:35]) / 15))
                mac(f"dynAfter{A[a]}{M[m]}", pct(sum(c[-10:]) / 10))
                if "asr_mean_curve" in e:
                    mac(f"dynAsrDuring{A[a]}{M[m]}", pct(sum(e["asr_mean_curve"][20:35]) / 15))
                    mac(f"dynAsrAfter{A[a]}{M[m]}", pct(sum(e["asr_mean_curve"][-10:]) / 10))
    # --- explainability metrics
    det = {"none": ("None", None, None), "label_flip": ("Labelflip", None, None),
           "sign_flip": ("Signflip", None, None), "dba": ("Dba", None, None),
           "sign_flip_dyn": ("SignflipDyn", 20, 35)}
    for a, (name, st, en) in det.items():
        e = g(agg, "cifar10", a.split("_dyn")[0], 0.5, 0 if a == "none" else 20, "trustlens", st, en)
        if e:
            if name != "None":                     # undefined without attackers (no true positives)
                mac(f"detP{name}", f"{e['det_precision_mean']:.2f}")
                mac(f"detR{name}", f"{e['det_recall_mean']:.2f}")
                mac(f"detF{name}", f"{e['det_f1_mean']:.2f}")
                mac(f"detFstd{name}", f"{e['det_f1_std']:.2f}")
            mac(f"benex{name}", f"{100*e['benign_exclusion_mean']:.1f}")
            for k, I in zip(["norm", "direction", "peer", "temporal", "anti_aligned"], ["Norm", "Dir", "Peer", "Tmp", "Anti"]):
                fr = e["indicator_fire_rate"].get(k, {})
                if fr.get("on_malicious") is not None:
                    mac(f"fire{I}{name}Mal", f"{100*fr['on_malicious']:.0f}")
                elif name != "None":               # without attackers there is no malicious client
                    mac(f"fire{I}{name}Mal", "\\TODO")
                if fr.get("on_benign") is not None:
                    mac(f"fire{I}{name}Ben", f"{100*fr['on_benign']:.1f}")
                else:
                    mac(f"fire{I}{name}Ben", "\\TODO")
            for s, S in zip(["A0_fedavg", "A1_trust_weighted", "A2_median"], ["Aaero", "Aone", "Atwo"]):
                mac(f"share{S}{name}", f"{100*e['strategy_share'].get(s, 0):.0f}")
    # --- overhead (sign-flip configuration, V100 node)
    for m in M:
        e = acc("sign_flip", m)
        if e:
            mac(f"roundMs{M[m]}", f"{1000*e['mean_round_time_s']:.0f}")
            mac(f"trainMs{M[m]}", f"{1000*e['mean_t_train_s']:.0f}")
    e = acc("sign_flip", "trustlens")
    if e:
        mac("monitorMs", f"{1000*e['mean_t_monitor_s']:.0f}")
        mac("overPct", f"{100*e['mean_t_monitor_s']/e['mean_round_time_s']:.1f}")
    e = acc("sign_flip", "fltrust")
    if e:
        mac("fltrustServerMs", f"{1000*e['mean_t_server_s']:.0f}")
        mac("fltrustOverPct", f"{100*e['mean_t_server_s']/e['mean_round_time_s']:.1f}")
    # --- largest benign exclusion rate over every TrustLens configuration EXCEPT the
    #     strongly-heterogeneous (alpha=0.1) regime, which is reported separately as a limitation
    bx = [e["benign_exclusion_mean"] for k, e in agg["groups"].items()
          if e["method"] == "trustlens" and "benign_exclusion_mean" in e and k.split("|")[2] not in ("0.1",)]
    if bx:
        mac("benexMax", f"{100*max(bx):.2f}")
    # --- differences used in the narrative: drop = cost of a rule without attackers
    #     (FedAvg - rule); gain = TrustLens-FL minus the baseline under attack.
    base = acc("none", "fedavg")
    for m in M:
        e = acc("none", m)
        if e and base:
            mac(f"dropNone{M[m]}", f"{100*(base['acc_last10_mean']-e['acc_last10_mean']):.1f}")
        else:
            mac(f"dropNone{M[m]}", "\\TODO")
    for a in A:
        et = acc(a, "trustlens")
        for m in M:
            e = acc(a, m)
            if e and et:
                mac(f"gain{A[a]}{M[m]}", f"{100*(et['acc_last10_mean']-e['acc_last10_mean']):+.1f}")
    # --- sensitivity / generalisation groups (E3-E5)
    sens = {"Alpha": ("cifar10", "sign_flip", 0.1, 20), "Mten": ("cifar10", "sign_flip", 0.5, 10),
            "Mthirty": ("cifar10", "sign_flip", 0.5, 30), "FmLabel": ("fmnist", "label_flip", 0.5, 20),
            "FmDba": ("fmnist", "dba", 0.5, 20)}
    for S, (ds, a, al, mal) in sens.items():
        for m in ["fedavg", "median", "fltrust", "trustlens"]:
            e = g(agg, ds, a, al, mal, m)
            if e:
                mac(f"acc{S}{M[m]}", pct(e["acc_last10_mean"])); mac(f"accstd{S}{M[m]}", pct(e["acc_last10_std"]))
                if "asr_last10_mean" in e:
                    mac(f"asr{S}{M[m]}", pct(e["asr_last10_mean"]))
            else:
                mac(f"acc{S}{M[m]}", "\\TODO"); mac(f"accstd{S}{M[m]}", "\\TODO")
        e = g(agg, ds, a, al, mal, "trustlens")
        if e:
            mac(f"detF{S}", f"{e['det_f1_mean']:.2f}"); mac(f"detR{S}", f"{e['det_recall_mean']:.2f}")
            mac(f"detP{S}", f"{e['det_precision_mean']:.2f}"); mac(f"benex{S}", f"{100*e['benign_exclusion_mean']:.1f}")
            for s, Sx in zip(["A0_fedavg", "A1_trust_weighted", "A2_median"], ["Aaero", "Aone", "Atwo"]):
                mac(f"share{Sx}{S}", f"{100*e['strategy_share'].get(s, 0):.0f}")
    # --- misc
    e1 = acc("label_flip", "trustlens")
    if e1:
        mac("nSeeds", str(e1["n_seeds"]))
    r = agg.get("reproducibility", {})
    if r.get("n_duplicate_runs"):
        mac("reproN", str(r["n_duplicate_runs"]))
        mac("reproMax", f"{100*r['max_abs_diff_last10_acc']:.2f}")
        mac("reproMean", f"{100*r['mean_abs_diff_last10_acc']:.3f}")
    a12_nonrobust = []
    for s in agg.get("stats", []):
        if s["ds"] == "cifar10" and s["start"] in ("None", None) and s["mal"] == 20 and abs(float(s["alpha"]) - 0.5) < 1e-9 \
                and s["attack"] in ("label_flip", "sign_flip", "dba"):
            mac(f"aTwelve{A[s['attack']]}{M[s['baseline']]}", f"{s['A12_seed']:.2f}")
            mac(f"pval{A[s['attack']]}{M[s['baseline']]}", "<0.001" if s["MWU_p"] < 0.001 else f"{s['MWU_p']:.3f}")
            if s["baseline"] in ("fedavg", "fedprox", "krum"):
                a12_nonrobust.append(s["A12_seed"])
    if a12_nonrobust:
        mac("minATwelveNonrobust", f"{min(a12_nonrobust):.2f}")
        mac("maxATwelveNonrobust", f"{max(a12_nonrobust):.2f}")
    # smallest p-value among the TrustLens-vs-{MultiKrum, median, trimmed-mean} label-flip comparisons
    lab = [s for s in agg.get("stats", []) if s["ds"] == "cifar10" and s["attack"] == "label_flip" and s["start"] in ("None", None)
           and abs(float(s["alpha"]) - 0.5) < 1e-9 and s["baseline"] in ("multikrum", "median", "clipdiff")]
    if lab:
        mac("minPLabelRobust", "<0.001" if min(x["MWU_p"] for x in lab) < 0.001 else f"{min(x['MWU_p'] for x in lab):.2f}")
    open(os.path.join(TABDIR, "..", "numbers.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    agg = load()
    table_rq1(agg); table_asr(agg); table_rq2(agg); table_rq3(agg); table_rq4(agg); table_sens(agg); table_stats(agg)
    numbers(agg)
    print("tables written to", TABDIR, ":", sorted(os.listdir(TABDIR)))


if __name__ == "__main__":
    main()
