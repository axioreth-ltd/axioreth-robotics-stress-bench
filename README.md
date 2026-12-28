# AXIORETH Robotics Generalization-Stress & Conformal EIV Benchmark Suite (v2.0)

[![License: MIT](https://img.shields.io/badge/License-MIT-0B1F3A.svg)](LICENSE)
[![Compute: CPU-Only](https://img.shields.io/badge/Compute-100%25%20CPU--Only%20(%240%20GPU)-059669.svg)](#)
[![Bootstrap: 1000 Resamples](https://img.shields.io/badge/Stats-1%2C000%20Bootstrap%2095%25%20CI-0284C7.svg)](#)
[![Merkle: SHA-256 Verified](https://img.shields.io/badge/Evidence-SHA--256%20Merkle%20Manifest-D97706.svg)](results/evidence_manifest.json)

**Author:** Bilal Razzaq — **AXIORETH LTD** (UK Company No. 17652441, 124–128 City Road, London EC1V 2NX) | [axioreth.com/research](https://axioreth.com/research)

![AXIORETH Robotics Generalization-Stress & Conformal EIV Results](figures/fig1_robotics_eiv_stress.png)

## What's New in v2.0 (Phase 2B Breakthrough)
1. **`AxiorethKalmanEIV` (Errors-in-Variables Innovation-Normalised Detector):** Strictly unsupervised on normal training telemetry. Combines a non-recursive causal 3-tap median impulse/dropout gate with exact Jacobian-propagated input-corruption variance $\text{Var}(r_{t,k}) = \sigma_k^2 + \sum_j W_{j,k}^2 v_{\text{in}}(t,j)$ and causal Huber-EWMA drift cancellation.
   - **`ood_noise` PR-AUC:** jumped from **0.3961** (v1) to **0.9810 [0.9693, 0.9900]** (**+147.7%**, **3.41×** IsolationForest).
   - **`combined_severe` PR-AUC:** jumped from **0.3890** (v1) to **0.8131 [0.7614, 0.8598]** (**+109.0%**, **3.21×** IsolationForest).
2. **Distribution-Free Online Adaptive Conformal Inference (ACI, $\alpha=0.05$):** Maintains **0.929–0.952** normal coverage under severe OOD shift where v1 static thresholds collapse to **0.309**.

> **Public Dataset Attribution:** Includes 105 real collaborative-robot dynamics windows from the public UR5e research dataset (`data/ur5e_public_sample.json`) as independent public benchmark data. **AXIORETH LTD has no institutional partnership or endorsement from any dataset publisher.** Zero proprietary AXIORETH PFX core internals are disclosed.

## Verified Empirical Results (1,000 Bootstrap Resamples, 95% CIs)

### Suite A: 6-DOF Coupled Robot Dynamics Stress (1,200 test windows)
| Stress Regime | Detector | PR-AUC (95% CI) | ROC-AUC | F1 | ACI Coverage ($1-\alpha=0.95$) | ACI Fault Recall | Est. CPU Energy (J/1M) |
|---|---|---:|---:|---:|---:|---:|---:|
| `clean` | **AxiorethKalmanEIV (v2)** | **0.9998 [0.9994, 1.0000]** | 1.0000 | 0.9944 | 0.821 *(Static 0.989)* | 1.000 | 1,094.9 |
| `clean` | AxiorethPublicRobustResidual (v1) | 1.0000 [0.9998, 1.0000] | 1.0000 | 0.9944 | 0.818 *(Static 0.990)* | 1.000 | **287.0** |
| `clean` | IsolationForest | 0.3152 [0.2675, 0.3777] | 0.7432 | 0.4167 | 0.925 | 0.283 | 377.4 |
| `thermal_drift` | **AxiorethKalmanEIV (v2)** | **0.9999 [0.9996, 1.0000]** | 1.0000 | 0.9944 | 0.822 *(Static 0.991)* | 1.000 | 1,056.8 |
| `sensor_dropout_20pct` | **AxiorethKalmanEIV (v2)** | **0.8775 [0.8327, 0.9153]** | 0.9778 | 0.8131 | **0.922** | **0.928** | 1,009.3 |
| `ood_noise` | **AxiorethKalmanEIV (v2)** | **0.9810 [0.9693, 0.9900]** | 0.9966 | 0.9247 | **0.952** | **0.961** | 1,013.7 |
| `ood_noise` | IsolationForest | 0.2875 [0.2434, 0.3522] | 0.7208 | 0.3947 | 0.917 | 0.261 | 386.9 |
| `combined_severe` | **AxiorethKalmanEIV (v2)** | **0.8131 [0.7614, 0.8598]** | **0.9514** | **0.7258** | **0.929** | **0.778** | 1,202.1 |
| `combined_severe` | AxiorethPublicRobustResidual (v1) | 0.3890 [0.3396, 0.4524] | 0.8698 | 0.5913 | 0.409 *(Static 0.309)* | 1.000 | 294.2 |
| `combined_severe` | OneClassSVM | 0.2770 [0.2360, 0.3263] | 0.7595 | 0.4539 | 0.889 | 0.217 | 68.3 |
| `combined_severe` | LocalOutlierFactor | 0.2554 [0.2201, 0.3026] | 0.7565 | 0.4405 | 0.819 | 0.294 | 4,445.2 |
| `combined_severe` | IsolationForest | 0.2536 [0.2155, 0.3064] | 0.6969 | 0.3636 | 0.894 | 0.244 | 386.0 |

### Suite B: Real Public UR5e Cobot Dynamics (105 windows)
- `clean`: `AxiorethKalmanEIV` PR-AUC **0.6263 [0.5149, 0.7814]** (ACI coverage **1.000**, 1,221 J/1M) vs `IsolationForest` **0.6623 [0.5393, 0.8091]** (4,016 J/1M, 3.3× higher energy).

## Quick Start & Verification
```bash
pip install -r requirements.txt
PYTHONPATH=src python -m axioreth_robotics_bench.runner
PYTHONPATH=src pytest -v
```

## Citation
```bibtex
@software{razzaq2026_axioreth_robotics_bench,
  author       = {Razzaq, Bilal},
  title        = {{AXIORETH Robotics Generalization-Stress \& Conformal EIV Benchmark Suite}},
  year         = 2026,
  publisher    = {AXIORETH LTD},
  version      = {2.0.0},
  url          = {https://github.com/axioreth-ltd/axioreth-robotics-stress-bench}
}
```
