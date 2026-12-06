# TrustLens-FL

**Explainable Runtime Trust Monitoring and Self-Adaptive Aggregation for Trustworthy Federated Learning Systems**

Artifact for the manuscript submitted to the Journal of Systems and Software (special issue *Software Engineering for Trustworthy Systems and Advanced Applications*).

## What it is

TrustLens-FL is a runtime layer for federated learning (FL) systems that follows the
MAPE-K reference model:

| MAPE-K phase | Component | What it does |
|---|---|---|
| Monitor | `trustlens.TrustLens.analyze` (I/O) | collects per-client updates and norms (no raw data) |
| Analyze | four explainable indicators I1–I4 | norm anomaly, directional consistency, peer consistency (mean cosine to all peers), temporal consistency → robust MAD z-scores → evidence |
| Plan | strategy selection | estimates contamination `rho_hat`, picks A0 FedAvg / A1 trust-weighted / A2 median |
| Execute | `TrustLens.aggregate` | applies the selected aggregation rule |
| Knowledge | previous-round updates + decision log | temporal indicator and audit trail |

Every decision is deterministic and auditable: for each flagged client the trace records
which indicators exceeded the threshold `kappa` and by how much (see `explain_client`).

## Layout

```
trustlens_fl/
├── requirements.txt
├── src/
│   ├── utils.py         seeding, flat (un)flattening, JSONL logging, timers
│   ├── models.py        normalisation-free SmallCNN (vmap-compatible)
│   ├── data.py          CIFAR-10 / FMNIST + Dirichlet non-IID partition + root set
│   ├── attacks.py       LabelFlip, SignFlip, DBA backdoor (with attack windows)
│   ├── aggregators.py   FedAvg, (Multi-)Krum, Median, TrimmedMean, FLTrust
│   ├── trustlens.py     trust indicators, evidence rule, strategy planning, explanation
│   └── fed_engine.py    vectorised multi-client FL engine (torch.func.vmap), MAPE-K loop
└── scripts/
    ├── run_experiment.py  one run (dataset x attack x method x seed) -> results/<exp>/
    └── run_all.py         experiment matrix driver (suites, shards, resumable)
```

## Running

```bash
pip install -r requirements.txt            # torch >= 2.0 is the only hard requirement
python scripts/run_experiment.py --dataset cifar10 --attack sign_flip --method trustlens --seed 42
python scripts/run_all.py --suite smoke                       # 2 short runs
python scripts/run_all.py --suite main --shard 0/2            # GPU 0 (set CUDA_VISIBLE_DEVICES=0)
python scripts/run_all.py --suite main --shard 1/2            # GPU 1
python scripts/run_all.py --suite sens  --shard 0/2
```

Output per run: `config.json` (configuration, malicious ids, label distribution),
`rounds.jsonl` (per-round accuracy / loss / ASR / timings / trust decisions),
`summary.json` (last-10-round statistics, detection F1, benign exclusion rate, timings).

## Methods and attacks

* Methods: `fedavg`, `fedprox`, `krum`, `multikrum`, `median`, `trimmedmean`, `fltrust`, `trustlens`
* Attacks: `none`, `label_flip`, `sign_flip`, `dba` (distributed backdoor; ASR measured with the full trigger)
* Attack window: `--attack-start` / `--attack-end` (malicious clients behave benignly outside the window)

## Reproducibility

`--seed` fixes the data partition, the malicious-client set, initialisation and all
sampling; the same seed yields identical client shards for every method.
