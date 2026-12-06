"""Experiment-matrix driver.

Splits the campaign into independent single-run jobs and executes the ones belonging to
this shard (``--shard i/n``) sequentially, skipping runs whose ``summary.json`` already
exists (so the driver is resumable after interruption).

Suites:
  smoke  -- two short runs to verify the stack and measure per-round speed
  main   -- E0 (benign), E1 (RQ1 static attacks), E2 (RQ2 dynamic attacks)
  sens   -- E5 (non-IID alpha / malicious fraction), E6 (FMNIST generalisation)

Usage:
  python run_all.py --suite smoke
  python run_all.py --suite main --shard 0/2     # GPU 0
  python run_all.py --suite main --shard 1/2     # GPU 1
"""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 123, 456]
SEEDS_EXTRA = [789, 2024]           # seeds 4-5 for the core E0/E1 tables (suite seeds5)
SEEDS10 = [7, 99, 321, 555, 2025]  # seeds 6-10: E0/E1 on 10 seeds total (suite seeds10)
RQ1_METHODS = ["fedavg", "fedprox", "krum", "multikrum", "median", "clipdiff", "fltrust", "trustlens"]
DYN_METHODS = ["fedavg", "median", "clipdiff", "fltrust", "trustlens"]
SENS_METHODS = ["fedavg", "median", "fltrust", "trustlens"]


def job(**kw) -> dict:
    base = dict(dataset="cifar10", attack="none", method="fedavg", seed=42, clients=20,
                frac_mal=0.2, alpha=0.5, rounds=50, attack_start=0, attack_end=-1)
    base.update(kw)
    if base["attack"] == "none":
        base["frac_mal"] = 0.0
    return base


def suite_smoke() -> list:
    return [job(attack="sign_flip", method="trustlens", rounds=3),
            job(attack="sign_flip", method="fedavg", rounds=3)]


def suite_main() -> list:
    return suite_benign() + suite_static() + suite_dynamic()


def suite_benign() -> list:
    # E0 -- benign setting: does the monitor hurt when nobody attacks?
    return [job(method=m, seed=s)
            for m, s in itertools.product(["fedavg", "median", "krum", "fltrust", "trustlens"], SEEDS)]


def suite_static() -> list:
    # E1 -- RQ1 static attacks (active from round 0)
    return [job(attack=a, method=m, seed=s)
            for a, m, s in itertools.product(["label_flip", "sign_flip", "dba"], RQ1_METHODS, SEEDS)]


def suite_dynamic() -> list:
    # E2 -- RQ2 dynamic attacks (active in rounds [20, 35))
    return [job(attack=a, method=m, seed=s, attack_start=20, attack_end=35)
            for a, m, s in itertools.product(["sign_flip", "dba"], DYN_METHODS, SEEDS)]


def suite_static_dba() -> list:
    # E1 subset -- the static DBA block only (for off-loading to a second machine).
    return [job(attack="dba", method=m, seed=s)
            for m, s in itertools.product(RQ1_METHODS, SEEDS)]


def suite_seeds5() -> list:
    # Seeds 4-5 for the core tables (E0 + E1) so that every headline number rests on 5 seeds.
    # Index parity: even = seed 789 (shards 0/4, 2/4), odd = seed 2024 (shards 1/4, 3/4).
    out = [job(method=m, seed=s) for m, s in itertools.product(["fedavg", "median", "krum", "fltrust", "trustlens"], SEEDS_EXTRA)]
    out += [job(attack=a, method=m, seed=s)
            for a, m, s in itertools.product(["label_flip", "sign_flip", "dba"], RQ1_METHODS, SEEDS_EXTRA)]
    return out


def suite_benign_full() -> list:
    # Complete the "No attack" column of Table 1 for the rules not covered by E0 (5 seeds).
    return [job(method=m, seed=s)
            for m, s in itertools.product(["fedprox", "multikrum", "clipdiff"], SEEDS + SEEDS_EXTRA)]


def suite_sens() -> list:
    out = []
    # E5a -- stronger statistical heterogeneity
    for m, s in itertools.product(SENS_METHODS, SEEDS):
        out.append(job(attack="sign_flip", method=m, seed=s, alpha=0.1))
    # E5b -- malicious fraction 10% / 30%
    for f, m, s in itertools.product([0.1, 0.3], SENS_METHODS, SEEDS):
        out.append(job(attack="sign_flip", method=m, seed=s, frac_mal=f))
    # E6 -- second dataset
    for a, m, s in itertools.product(["label_flip", "dba"], SENS_METHODS, SEEDS):
        out.append(job(dataset="fmnist", attack=a, method=m, seed=s))
    return out


def suite_retrust() -> list:
    # Every TrustLens job of the campaign (E0 + E1 + E2 + E3-E5 + the two extra seeds), for
    # re-running only the proposed method after an algorithmic change -- the baselines are
    # deterministic and unchanged, so they do not need to be re-run.
    out = [job(method="trustlens", seed=s) for s in SEEDS + SEEDS_EXTRA]                    # E0 (5 seeds)
    out += [job(attack=a, method="trustlens", seed=s)
            for a, s in itertools.product(["label_flip", "sign_flip", "dba"], SEEDS + SEEDS_EXTRA)]  # E1 (5 seeds)
    out += [job(attack=a, method="trustlens", seed=s, attack_start=20, attack_end=35)
            for a, s in itertools.product(["sign_flip", "dba"], SEEDS)]                    # E2 (3 seeds)
    for s in SEEDS:                                                                        # E3 -- alpha 0.1
        out.append(job(attack="sign_flip", method="trustlens", seed=s, alpha=0.1))
    for f, s in itertools.product([0.1, 0.3], SEEDS):                                      # E4 -- mal 10% / 30%
        out.append(job(attack="sign_flip", method="trustlens", seed=s, frac_mal=f))
    for a, s in itertools.product(["label_flip", "dba"], SEEDS):                           # E5 -- FMNIST
        out.append(job(dataset="fmnist", attack=a, method="trustlens", seed=s))
    return out


def suite_retrust10() -> list:
    """Every TrustLens job of the campaign, extended to the 5 extra seeds, for re-running the
    proposed method after an algorithmic change (baselines for the new seeds are in suite_newseeds)."""
    out = suite_retrust()
    out += [job(method="trustlens", seed=s) for s in SEEDS10]                              # E0, seeds 6-10
    out += [job(attack=a, method="trustlens", seed=s)
            for a, s in itertools.product(["label_flip", "sign_flip", "dba"], SEEDS10)]   # E1, seeds 6-10
    return out


def suite_clipdiff() -> list:
    """The clip-gradient-differences baseline (Malinovsky et al., NeurIPS 2024) at 10 seeds
    for E0/E1 and 3 seeds for E2, replacing Trimmed mean."""
    seeds10 = SEEDS + SEEDS_EXTRA + SEEDS10
    out = [job(method="clipdiff", seed=s) for s in seeds10]                            # E0
    out += [job(attack=a, method="clipdiff", seed=s)
            for a, s in itertools.product(["label_flip", "sign_flip", "dba"], seeds10)]  # E1
    out += [job(attack=a, method="clipdiff", seed=s, attack_start=20, attack_end=35)
            for a, s in itertools.product(["sign_flip", "dba"], SEEDS)]                # E2
    return out


def suite_newseeds() -> list:
    """E0 + E1 for the five extra seeds and every baseline method (the TrustLens rows of these
    seeds live in suite_retrust10)."""
    methods = [m for m in RQ1_METHODS if m != "trustlens"]
    out = [job(method=m, seed=s) for m, s in itertools.product(methods, SEEDS10)]
    out += [job(attack=a, method=m, seed=s)
            for a, m, s in itertools.product(["label_flip", "sign_flip", "dba"], methods, SEEDS10)]
    return out


SUITES = {"smoke": suite_smoke, "main": suite_main, "sens": suite_sens,
          "dyn": suite_dynamic,          # E2 only (can be off-loaded to another machine)
          "dba": suite_static_dba,       # E1 static-DBA block only (off-loadable)
          "seeds5": suite_seeds5,        # seeds 789/2024 for E0 + E1 (even/odd shards per seed)
          "benign_full": suite_benign_full,   # completes the no-attack column (FedProx, Multi-Krum, Clip-GD)
          "retrust": suite_retrust,      # every TrustLens job, for a re-run of the proposed method
          "retrust10": suite_retrust10,  # every TrustLens job incl. the 5 extra seeds (v2b re-run)
          "newseeds": suite_newseeds,    # E0 + E1 baselines for the 5 extra seeds (10 seeds total)
          "clipdiff": suite_clipdiff,    # the NeurIPS-2024 clip-gradient-differences baseline
          "benign": suite_benign, "static": suite_static}


def exp_name(j: dict) -> str:
    name = f"{j['dataset']}_{j['attack']}_a{j['alpha']}_m{int(round(j['frac_mal'] * 100))}_{j['method']}_s{j['seed']}"
    if j["attack"] != "none" and (j["attack_start"] > 0 or j["attack_end"] > 0):
        name += f"_dyn{j['attack_start']}-{j['attack_end']}"
    if j.get("rounds", 50) != 50:
        name += f"_r{j['rounds']}"
    return name


def to_args(j: dict, out_dir: str) -> list:
    args = [sys.executable, os.path.join(HERE, "run_experiment.py"),
            "--dataset", j["dataset"], "--attack", j["attack"], "--method", j["method"],
            "--seed", str(j["seed"]), "--clients", str(j["clients"]),
            "--frac-mal", str(j["frac_mal"]), "--alpha", str(j["alpha"]),
            "--rounds", str(j["rounds"]), "--attack-start", str(j["attack_start"]),
            "--attack-end", str(j["attack_end"]), "--out", out_dir]
    if j.get("rounds", 50) != 50:                 # keep smoke-run names distinct from full runs
        args += ["--tag", f"r{j['rounds']}"]
    return args


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True, choices=list(SUITES))
    p.add_argument("--shard", default="0/1", help="i/n: run jobs with index % n == i")
    p.add_argument("--out", default=os.environ.get("TRUSTLENS_OUT", "results"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="re-run even if summary.json exists (overwrites the run)")
    a = p.parse_args()

    i, n = (int(x) for x in a.shard.split("/"))
    jobs = [j for k, j in enumerate(SUITES[a.suite]()) if k % n == i]
    print(f"suite={a.suite} shard={i}/{n} jobs={len(jobs)}", flush=True)
    if a.dry_run:
        for j in jobs:
            print(" ", exp_name(j))
        return

    done = skipped = 0
    t0 = time.time()
    for j in jobs:
        name = exp_name(j)
        if not a.force and os.path.exists(os.path.join(a.out, name, "summary.json")):
            skipped += 1
            continue
        print(f"\n=== [{done + skipped + 1}/{len(jobs)}] {name} (elapsed {(time.time() - t0) / 60:.1f} min) ===", flush=True)
        r = subprocess.run(to_args(j, a.out))
        if r.returncode != 0:
            print(f"!!! FAILED {name} rc={r.returncode}", flush=True)
        done += 1
    print(f"\nshard {i}/{n} finished: ran={done} skipped={skipped} total={(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
