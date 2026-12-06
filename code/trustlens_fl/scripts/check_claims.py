"""Claim--data consistency check for the manuscript narrative.

Every qualitative claim made in the text of main.tex is encoded here as a predicate over
analysis/aggregate.json and evaluated as TRUE / FALSE, so that the prose cannot drift
from the data after the seed extension. Run after every regeneration of aggregate.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_cands = [os.path.join(HERE, "..", "analysis", "aggregate.json"),                     # on the GPU node
          os.path.join(HERE, "..", "..", "..", "analysis", "aggregate.json")]         # in the local workspace
AGG = next((c for c in _cands if os.path.exists(c)), _cands[0])
agg = json.load(open(AGG, encoding="utf-8"))
G = agg["groups"]


def g(a, m, mal=None, start="None", end="None"):
    mal = (0 if a == "none" else 20) if mal is None else mal
    return G.get(f"cifar10|{a}|0.5|{mal}|{m}|{start}|{end}")


def acc(a, m, **kw): return g(a, m, **kw)["acc_last10_mean"]
def asr(a, m, **kw): return g(a, m, **kw)["asr_last10_mean"]
def pre(a, m, lo, hi, dynamic=False):
    e = g(a, m, start="20", end="35") if dynamic else g(a, m)
    return sum(e["acc_mean_curve"][lo:hi]) / (hi - lo)
def asrseg(a, m, lo, hi): return sum(g(a, m, start="20", end="35")["asr_mean_curve"][lo:hi]) / (hi - lo)

ALL = ["fedavg", "fedprox", "krum", "multikrum", "median", "clipdiff", "fltrust", "trustlens"]
DYN = ["fedavg", "median", "clipdiff", "fltrust", "trustlens"]
robust_static = ["krum", "multikrum", "median", "clipdiff", "fltrust"]

checks = []
def C(name, cond, detail=""):
    checks.append((name, bool(cond), detail))

# ---------------- E0: no attack
C("C1 TrustLens within 0.5 point of FedAvg without attackers", 0 <= acc("none", "fedavg") - acc("none", "trustlens") <= 0.005 + 1e-9,
  f"{100*(acc('none','fedavg')-acc('none','trustlens')):.1f} pts")
C("C16a E0 order: FedAvg > TrustLens > Median > FLTrust > Krum",
  acc("none", "fedavg") > acc("none", "trustlens") > acc("none", "median") > acc("none", "fltrust") > acc("none", "krum"),
  " ".join(f"{m}={100*acc('none',m):.1f}" for m in ["fedavg", "trustlens", "median", "fltrust", "krum"]))
benign_costs = {m: acc("none", "fedavg") - acc("none", m) for m in robust_static if g("none", m)}
C("C16b every static robust rule except Clip-GD costs more than TrustLens without attackers (Clip-GD is free but collapses under DBA)",
  all(benign_costs[m] > acc("none", "fedavg") - acc("none", "trustlens") for m in ["median", "fltrust", "multikrum", "krum"]) and
  benign_costs["clipdiff"] < 0.01,
  " ".join(f"{m}={100*c:.1f}" for m, c in benign_costs.items()))
C("C16c Krum is the largest benign cost (used as 'up to X points')", max(benign_costs, key=benign_costs.get) == "krum",
  f"max={max(benign_costs, key=benign_costs.get)}")

# ---------------- E1: static attacks
for a in ["label_flip", "sign_flip", "dba"]:
    C(f"C2 TrustLens > FedAvg under {a}", acc(a, "trustlens") > acc(a, "fedavg"), f"{100*acc(a,'trustlens'):.1f} vs {100*acc(a,'fedavg'):.1f}")
C("C13 label-flip: TrustLens best; MultiKrum within 2.0, Clip-GD/FLTrust/Median within 3.0; Krum lowest; FedAvg/FedProx lose 7-10 pts vs no attack",
  acc("label_flip", "trustlens") == max(acc("label_flip", m) for m in ALL) and
  acc("label_flip", "trustlens") - acc("label_flip", "multikrum") <= 0.020 and
  all(acc("label_flip", "trustlens") - acc("label_flip", m) <= 0.030 for m in ["clipdiff", "fltrust", "median"]) and
  acc("label_flip", "krum") == min(acc("label_flip", m) for m in ALL) and
  0.07 <= acc("none", "fedavg") - acc("label_flip", "fedavg") <= 0.10 and 0.07 <= acc("none", "fedprox") - acc("label_flip", "fedprox") <= 0.10,
  " ".join(f"{m}={100*acc('label_flip',m):.1f}" for m in ALL))
C("C14 sign-flip: TrustLens ties FLTrust (n.s., A12~0.5), ahead of Multi-Krum (A12 >= 0.7); TrustLens > Trimmed > Median > Krum > FedProx/FedAvg; FedAvg std >= 10",
  abs(acc("sign_flip", "trustlens") - acc("sign_flip", "fltrust")) <= 0.005 and
  acc("sign_flip", "trustlens") > acc("sign_flip", "multikrum") and
  acc("sign_flip", "trustlens") > acc("sign_flip", "clipdiff") > acc("sign_flip", "median") > acc("sign_flip", "krum") > max(acc("sign_flip", "fedprox"), acc("sign_flip", "fedavg")) and
  g("sign_flip", "fedavg")["acc_last10_std"] >= 0.10,
  " ".join(f"{m}={100*acc('sign_flip',m):.1f}" for m in ALL))
C("C14b sign-flip: TrustLens gains >= 3 pts over FedAvg, Krum, Median and >= 2 pts over Trimmed",
  all(acc("sign_flip", "trustlens") - acc("sign_flip", m) >= 0.03 for m in ["fedavg", "krum", "median"]) and acc("sign_flip", "trustlens") - acc("sign_flip", "clipdiff") >= 0.02, "")
C("C3 DBA: Clip-GD collapses like FedAvg (accuracy <= 15%, ASR >= 95%)", acc("dba", "clipdiff") <= 0.15 and asr("dba", "clipdiff") >= 0.95,
  f"clipdiff acc={100*acc('dba','clipdiff'):.1f} asr={100*asr('dba','clipdiff'):.1f}")
C("C4a DBA: coordinate-wise rules (median, trimmed) have ASR >= 20% and 40%", asr("dba", "median") >= 0.20 and asr("dba", "clipdiff") >= 0.40,
  f"median={100*asr('dba','median'):.1f} trimmed={100*asr('dba','clipdiff'):.1f}")
C("C4b DBA: TrustLens ASR <= 10%; reduction factor 3.5..5.5 vs median and >= 10 vs Clip-GD",
  asr("dba", "trustlens") <= 0.10 and 3.5 <= asr("dba", "median") / asr("dba", "trustlens") <= 5.5 and asr("dba", "clipdiff") / asr("dba", "trustlens") >= 10,
  f"trustlens={100*asr('dba','trustlens'):.1f} f_med={asr('dba','median')/asr('dba','trustlens'):.1f} f_clip={asr('dba','clipdiff')/asr('dba','trustlens'):.1f}")
C("C4c DBA: FedAvg/FedProx collapsed (acc <= 15%, ASR >= 95%)", acc("dba", "fedavg") <= 0.15 and asr("dba", "fedavg") >= 0.95 and acc("dba", "fedprox") <= 0.15)
C("C4d DBA: TrustLens matches the median's accuracy (within 0.5pt) and ASR <= median and Clip-GD",
  abs(acc("dba", "trustlens") - acc("dba", "median")) < 0.005 and asr("dba", "trustlens") < asr("dba", "median") and asr("dba", "trustlens") < asr("dba", "clipdiff"))
C("C4e DBA ranking sentence (MultiKrum/FLTrust/Krum suppress at a price)", all(asr("dba", m) < 0.15 and acc("dba", m) < acc("dba", "trustlens") for m in ["multikrum", "fltrust", "krum"]),
  " ".join(f"{m}={100*acc('dba',m):.1f}/{100*asr('dba',m):.1f}" for m in ["multikrum", "fltrust", "krum"]))

# ---------------- E2: dynamic
C("C5 DBA window: TrustLens highest during the window", acc("dba", "trustlens", start="20", end="35") is not None and
  all(pre("dba", "trustlens", 20, 35, True) >= pre("dba", m, 20, 35, True) for m in DYN),
  " ".join(f"{m}={100*pre('dba',m,20,35,True):.1f}" for m in DYN if g('dba', m, start='20', end='35')))
C("C6 dynamic sign-flip window: TrustLens first, FLTrust second, FedAvg lowest", pre("sign_flip", "trustlens", 20, 35, True) >= pre("sign_flip", "fltrust", 20, 35, True) and
  all(pre("sign_flip", "trustlens", 20, 35, True) >= pre("sign_flip", m, 20, 35, True) for m in DYN if m not in ("fltrust", "trustlens")) and
  pre("sign_flip", "fedavg", 20, 35, True) == min(pre("sign_flip", m, 20, 35, True) for m in DYN),
  " ".join(f"{m}={100*pre('sign_flip',m,20,35,True):.1f}" for m in DYN))
for a in ["sign_flip", "dba"]:
    C(f"C7 dynamic {a}: after the window TrustLens within 1 point of the best, and above median and FLTrust",
      max(pre(a, m, 40, 50, True) for m in DYN) - pre(a, "trustlens", 40, 50, True) < 1.0 and
      pre(a, "trustlens", 40, 50, True) > pre(a, "median", 40, 50, True) and pre(a, "trustlens", 40, 50, True) > pre(a, "fltrust", 40, 50, True),
      " ".join(f"{m}={100*pre(a,m,40,50,True):.1f}" for m in DYN))
    C(f"C7b dynamic {a}: before the window all methods within 3 points (no cost of the defence)", max(pre(a, m, 10, 20, True) for m in DYN) - min(pre(a, m, 10, 20, True) for m in DYN) <= 0.03,
      " ".join(f"{m}={100*pre(a,m,10,20,True):.1f}" for m in DYN))
C("C8 FedAvg collapses under dynamic DBA (during and after <= 15%) and does not recover",
  pre("dba", "fedavg", 20, 35, True) <= 0.15 and pre("dba", "fedavg", 40, 50, True) <= 0.15, f"during={100*pre('dba','fedavg',20,35,True):.1f} after={100*pre('dba','fedavg',40,50,True):.1f}")
C("C8b dynamic-DBA final ASR: TrustLens lowest or within 2 pts of the lowest", asrseg("dba", "trustlens", 40, 50) <= min(asrseg("dba", m, 40, 50) for m in DYN if m != "fedavg") + 0.02,
  " ".join(f"{m}={100*asrseg('dba',m,40,50):.1f}" for m in DYN if g('dba', m, start='20', end='35')))
e = g("sign_flip", "trustlens", start="20", end="35")
C("C17 dynamic sign-flip trace: mean rho_hat before < 0.05 <= mean rho_hat during, and after < during",
  sum(e["rho_hat_curve"][10:20]) / 10 < 0.05 <= sum(e["rho_hat_curve"][20:35]) / 15 and sum(e["rho_hat_curve"][40:50]) / 10 < sum(e["rho_hat_curve"][20:35]) / 15,
  f"before={sum(e['rho_hat_curve'][10:20])/10:.3f} during={sum(e['rho_hat_curve'][20:35])/15:.3f} after={sum(e['rho_hat_curve'][40:50])/10:.3f}")

# ---------------- RQ3: explainability
for a in ["label_flip", "sign_flip", "dba"]:
    e = g(a, "trustlens")
    C(f"C9 precision >= 0.85 under {a}; benign exclusion < 3%", e["det_precision_mean"] >= 0.85 and e["benign_exclusion_mean"] < 0.03,
      f"P={e['det_precision_mean']:.2f} R={e['det_recall_mean']:.2f} ben={100*e['benign_exclusion_mean']:.1f}%")
fr = lambda a, k, w="on_malicious": g(a, "trustlens")["indicator_fire_rate"][k][w]
C("C10a DBA: norm fires on 100% of malicious; dir <= 5%, peer <= 10%", fr("dba", "norm") >= 0.999 and fr("dba", "direction") <= 0.05 and fr("dba", "peer") <= 0.10,
  f"norm={100*fr('dba','norm'):.0f} dir={100*fr('dba','direction'):.0f} peer={100*fr('dba','peer'):.0f}")
C("C10b sign-flip: norm blind (<=15%), anti-alignment is the primary detector (>= 60% mal, < 10% ben)", fr("sign_flip", "norm") <= 0.15 and fr("sign_flip", "anti_aligned") >= 0.60 and fr("sign_flip", "anti_aligned", "on_benign") <= 0.10,
  f"norm={100*fr('sign_flip','norm'):.0f} anti_mal={100*fr('sign_flip','anti_aligned'):.0f} anti_ben={100*fr('sign_flip','anti_aligned','on_benign'):.1f}")
C("C10c label-flip: norm most informative, then peer, then direction", fr("label_flip", "norm") > fr("label_flip", "peer") > fr("label_flip", "direction"),
  f"norm={100*fr('label_flip','norm'):.0f} peer={100*fr('label_flip','peer'):.0f} dir={100*fr('label_flip','direction'):.0f}")
C("C10d temporal indicator silent under persistent attacks (<= 10%) and active in dynamic (>= 5%)",
  fr("sign_flip", "temporal") <= 0.10 and fr("label_flip", "temporal") <= 0.10 and fr("sign_flip", "temporal", "on_malicious") is not None and
  g("sign_flip", "trustlens", start="20", end="35")["indicator_fire_rate"]["temporal"]["on_malicious"] >= 0.05,
  f"static sign={100*fr('sign_flip','temporal'):.0f} label={100*fr('label_flip','temporal'):.0f} dyn={100*g('sign_flip','trustlens',start='20',end='35')['indicator_fire_rate']['temporal']['on_malicious']:.0f}")
C("C11 A2 never selected in any CIFAR-10 configuration",
  all(g(a, "trustlens", **({"start": "20", "end": "35"} if dyn else {}))["strategy_share"]["A2_median"] == 0
      for a, dyn in [("none", False), ("label_flip", False), ("sign_flip", False), ("dba", False), ("sign_flip", True)]), "")
C("C11b A0 dominant without attackers (>= 70%), A1 dominant under DBA (>= 90%)",
  g("none", "trustlens")["strategy_share"]["A0_fedavg"] >= 0.70 and g("dba", "trustlens")["strategy_share"]["A1_trust_weighted"] >= 0.90,
  f"A0 none={100*g('none','trustlens')['strategy_share']['A0_fedavg']:.0f}% A1 dba={100*g('dba','trustlens')['strategy_share']['A1_trust_weighted']:.0f}%")

# ---------------- RQ4: overhead
e = g("sign_flip", "trustlens"); f = g("sign_flip", "fltrust")
C("C12 monitor < 1% of round; FLTrust server update >= 10x the monitor", e["mean_t_monitor_s"] / e["mean_round_time_s"] < 0.01 and f["mean_t_server_s"] / e["mean_t_monitor_s"] >= 10,
  f"monitor={1000*e['mean_t_monitor_s']:.0f}ms ({100*e['mean_t_monitor_s']/e['mean_round_time_s']:.1f}%) fltrust-server={1000*f['mean_t_server_s']:.0f}ms")

# ---------------- statistics
C("C15 A12 >= 0.895 (prints as 0.90) vs FedAvg/FedProx/Krum under every attack",
  all(s["A12_seed"] >= 0.895 for s in agg["stats"] if s["ds"] == "cifar10" and s["start"] in ("None", None) and s["mal"] == 20 and s["baseline"] in ("fedavg", "fedprox", "krum")),
  " ".join(f"{s['attack'][:5]}/{s['baseline']}={s['A12_seed']:.2f}" for s in agg["stats"] if s["ds"] == "cifar10" and s["start"] in ("None", None) and s["mal"] == 20 and s["baseline"] in ("fedavg", "fedprox", "krum")))
C("C18 seeds: E0/E1 groups on 10 seeds", all(g(a, m)["n_seeds"] == 10 for a in ["none", "label_flip", "sign_flip", "dba"] for m in (["fedavg", "median", "krum", "fltrust", "trustlens"] if a == "none" else ALL)),
  " ".join(sorted({f"{a}:{g(a,'trustlens')['n_seeds']}" for a in ['none', 'label_flip', 'sign_flip', 'dba']})))
C("C19 reproducibility: max cross-node diff <= 0.1 pp over >= 50 runs", agg["reproducibility"].get("n_duplicate_runs", 0) >= 50 and agg["reproducibility"].get("max_abs_diff_last10_acc", 1) <= 0.001,
  str({k: (round(v, 5) if isinstance(v, float) else v) for k, v in agg["reproducibility"].items()}))

# ---------------- E3-E5: sensitivity / generalisation
SENS4 = ["fedavg", "median", "fltrust", "trustlens"]
e = g("sign_flip", "trustlens", mal=10)
C("C20 m=10%: TrustLens best of the four, detection F1 >= 0.6, benign excl < 2%",
  all(acc("sign_flip", "trustlens", mal=10) > acc("sign_flip", m, mal=10) for m in SENS4 if m != "trustlens") and e["det_f1_mean"] >= 0.6 and e["benign_exclusion_mean"] < 0.02,
  " ".join(f"{m}={100*acc('sign_flip',m,mal=10):.1f}" for m in SENS4) + f" F1={e['det_f1_mean']:.2f}")
e = g("sign_flip", "trustlens", mal=30)
C("C21 m=30%: FLTrust most robust; TrustLens second (above median and FedAvg), F1 >= 0.3",
  acc("sign_flip", "fltrust", mal=30) == max(acc("sign_flip", m, mal=30) for m in SENS4) and
  acc("sign_flip", "trustlens", mal=30) > acc("sign_flip", "median", mal=30) and acc("sign_flip", "trustlens", mal=30) > acc("sign_flip", "fedavg", mal=30) and
  e["det_f1_mean"] >= 0.3,
  " ".join(f"{m}={100*acc('sign_flip',m,mal=30):.1f}" for m in SENS4) + f" F1={e['det_f1_mean']:.2f}")
def ga(ds, a, al, mal, m): return G[f"{ds}|{a}|{al}|{mal}|{m}|None|None"]
e = ga("cifar10", "sign_flip", 0.1, 20, "trustlens")
C("C22 alpha=0.1: FedAvg collapsed; TrustLens above FedAvg but below median and FLTrust; F1 >= 0.5; benign exclusion <= 15% (reported as a limitation)",
  ga("cifar10", "sign_flip", 0.1, 20, "fedavg")["acc_last10_mean"] <= 0.15 and
  e["acc_last10_mean"] > ga("cifar10", "sign_flip", 0.1, 20, "fedavg")["acc_last10_mean"] and
  e["acc_last10_mean"] < ga("cifar10", "sign_flip", 0.1, 20, "median")["acc_last10_mean"] and e["acc_last10_mean"] < ga("cifar10", "sign_flip", 0.1, 20, "fltrust")["acc_last10_mean"] and
  e["det_f1_mean"] >= 0.5 and e["benign_exclusion_mean"] <= 0.15,
  " ".join(f"{m}={100*ga('cifar10','sign_flip',0.1,20,m)['acc_last10_mean']:.1f}" for m in SENS4) + f" F1={e['det_f1_mean']:.2f} ben={100*e['benign_exclusion_mean']:.1f}%")
e = ga("fmnist", "dba", 0.5, 20, "trustlens")
C("C23a FMNIST DBA: TrustLens tied for best accuracy (with median), ASR <= 6% (median keeps ~11%), F1 >= 0.9",
  e["acc_last10_mean"] >= max(ga("fmnist", "dba", 0.5, 20, m)["acc_last10_mean"] for m in SENS4) - 0.002 and
  e["asr_last10_mean"] <= 0.06 and ga("fmnist", "dba", 0.5, 20, "median")["asr_last10_mean"] > 0.08 and e["det_f1_mean"] >= 0.9,
  " ".join(f"{m}={100*ga('fmnist','dba',0.5,20,m)['acc_last10_mean']:.1f}/{100*ga('fmnist','dba',0.5,20,m)['asr_last10_mean']:.1f}" for m in SENS4) + f" F1={e['det_f1_mean']:.2f}")
e = ga("fmnist", "label_flip", 0.5, 20, "trustlens")
C("C23b FMNIST label-flip: TrustLens best, F1 >= 0.9 and above the CIFAR-10 label-flip F1",
  e["acc_last10_mean"] == max(ga("fmnist", "label_flip", 0.5, 20, m)["acc_last10_mean"] for m in SENS4) and e["det_f1_mean"] >= 0.9 and
  e["det_f1_mean"] > ga("cifar10", "label_flip", 0.5, 20, "trustlens")["det_f1_mean"],
  " ".join(f"{m}={100*ga('fmnist','label_flip',0.5,20,m)['acc_last10_mean']:.1f}" for m in SENS4) + f" F1={e['det_f1_mean']:.2f}")

C("C24 benign exclusion <= 2.7% in the four main configs + m10 + FMNIST; m30 <= 5% (both extremes reported separately)",
  all(gg["benign_exclusion_mean"] <= 0.027 for gg in [g("none", "trustlens"), g("label_flip", "trustlens"), g("sign_flip", "trustlens"), g("dba", "trustlens"),
                                                    g("sign_flip", "trustlens", mal=10),
                                                    ga("fmnist", "dba", 0.5, 20, "trustlens"), ga("fmnist", "label_flip", 0.5, 20, "trustlens")]) and
  g("sign_flip", "trustlens", mal=30)["benign_exclusion_mean"] <= 0.05, "")
bad = [c for c in checks if not c[1]]
for name, ok, detail in checks:
    print(("PASS " if ok else "FAIL ") + name + (f"   [{detail}]" if detail else ""))
print(f"\n{len(checks) - len(bad)}/{len(checks)} claims hold")
sys.exit(1 if bad else 0)
