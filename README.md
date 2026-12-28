# AXIORETH Robotics Generalization-Stress Benchmark Suite

**Author:** Bilal Razzaq — **AXIORETH LTD** (UK Co. No. 17652441, London) | [axioreth.com](https://axioreth.com)  
**License:** MIT | **Compute:** 100% CPU-Only ($0 GPU) | **Reproducibility:** Deterministic SHA-256 Merkle Evidence Manifests

Reproducible open-source evaluation harness for robotics fault and anomaly detection under out-of-distribution (OOD) generalization stress: heavy-tailed sensor noise, 20% random channel dropout, linear thermal/calibration drift, and combined severe stress.

> **Public Dataset Attribution:** Includes 105 real collaborative-robot dynamics windows from the public UR5e research dataset (`data/ur5e_public_sample.json`) as independent public benchmark data. AXIORETH LTD has no institutional partnership or endorsement from any dataset publisher. This repository contains only the MIT open-source reference detector and evaluation harness; zero proprietary AXIORETH PFX core internals are disclosed.

## Verified Empirical Results (1,000 Bootstrap Resamples, 95% CIs)

### Suite A: 6-DOF Coupled Robot Dynamics Generalization-Stress (1,200 test windows)
| Regime | Detector | PR-AUC (95% CI) | F1 (95% CI) | Throughput (win/s) | Est. CPU Energy (J / 1M) |
|---|---|---|---|---|---|
| `clean` | **AxiorethPublicRobustResidual** | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 46,208.3 | 324.40 |
| `clean` | **IsolationForest** | 0.3393 [0.2851, 0.4054] | 0.4167 [0.3696, 0.4662] | 18,703.3 | 799.82 |
| `clean` | **LocalOutlierFactor** | 0.8700 [0.8300, 0.9070] | 0.7857 [0.7351, 0.8301] | 7,498.4 | 10458.67 |
| `clean` | **OneClassSVM** | 0.7656 [0.7087, 0.8160] | 0.7115 [0.6500, 0.7613] | 133,370.4 | 111.94 |
| `clean` | **PCA-Reconstruction** | 0.6652 [0.5922, 0.7271] | 0.6476 [0.5927, 0.7007] | 126,109.8 | 638.66 |
| `thermal_drift` | **AxiorethPublicRobustResidual** | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 51,358.2 | 291.93 |
| `thermal_drift` | **IsolationForest** | 0.2976 [0.2498, 0.3579] | 0.4035 [0.3460, 0.4629] | 35,283.2 | 424.73 |
| `thermal_drift` | **LocalOutlierFactor** | 0.8353 [0.7869, 0.8785] | 0.7500 [0.6987, 0.7967] | 4,616.4 | 11021.44 |
| `thermal_drift` | **OneClassSVM** | 0.7220 [0.6564, 0.7800] | 0.6852 [0.6218, 0.7403] | 177,175.1 | 84.60 |
| `thermal_drift` | **PCA-Reconstruction** | 0.6363 [0.5609, 0.7040] | 0.6581 [0.6079, 0.7052] | 82,589 | 963.97 |
| `combined_severe` | **AxiorethPublicRobustResidual** | 0.3717 [0.3237, 0.4313] | 0.5795 [0.5263, 0.6314] | 49,632.5 | 302.07 |
| `combined_severe` | **IsolationForest** | 0.2664 [0.2232, 0.3213] | 0.3694 [0.3124, 0.4273] | 37,266.9 | 402.07 |
| `combined_severe` | **LocalOutlierFactor** | 0.3366 [0.2908, 0.3959] | 0.5507 [0.4991, 0.6031] | 6,833.3 | 10349.22 |
| `combined_severe` | **OneClassSVM** | 0.3015 [0.2570, 0.3563] | 0.4653 [0.4158, 0.5141] | 181,424.8 | 82.85 |
| `combined_severe` | **PCA-Reconstruction** | 0.3370 [0.2914, 0.3963] | 0.5174 [0.4661, 0.5643] | 280,144.6 | 245.01 |

### Suite B: Real Public UR5e Collaborative Robot Dynamics (Held-Out Stress Evaluation)
| Regime | Detector | PR-AUC (95% CI) | F1 (95% CI) | Throughput (win/s) | Est. CPU Energy (J / 1M) |
|---|---|---|---|---|---|
| `clean` | **AxiorethPublicRobustResidual** | 0.6019 [0.4871, 0.7618] | 0.4667 [0.3133, 0.5895] | 23,321.5 | 647.12 |
| `clean` | **IsolationForest** | 0.6372 [0.5096, 0.7871] | 0.4944 [0.3499, 0.6155] | 3,767.3 | 3984.22 |
| `clean` | **LocalOutlierFactor** | 0.6766 [0.5492, 0.8199] | 0.5778 [0.4473, 0.6875] | 1,541.8 | 59719.24 |
| `clean` | **OneClassSVM** | 0.5932 [0.4781, 0.7368] | 0.4889 [0.3457, 0.6061] | 79,135.6 | 191.90 |
| `clean` | **PCA-Reconstruction** | 0.5789 [0.4602, 0.7216] | 0.4494 [0.3059, 0.5774] | 87,375.3 | 174.43 |
| `combined_severe` | **AxiorethPublicRobustResidual** | 0.6346 [0.5160, 0.7905] | 0.5111 [0.3614, 0.6392] | 37,348.3 | 404.23 |
| `combined_severe` | **IsolationForest** | 0.8023 [0.6834, 0.9032] | 0.6889 [0.5646, 0.7843] | 3,029.2 | 4954.53 |
| `combined_severe` | **LocalOutlierFactor** | 0.8717 [0.7668, 0.9510] | 0.7111 [0.5882, 0.8041] | 976.3 | 56973.48 |
| `combined_severe` | **OneClassSVM** | 0.8981 [0.8212, 0.9531] | 0.7143 [0.5866, 0.8193] | 75,973.3 | 200.02 |
| `combined_severe` | **PCA-Reconstruction** | 0.8851 [0.8066, 0.9421] | 0.7126 [0.5789, 0.8140] | 86,521.3 | 176.05 |

## Cryptographic Audit Evidence
- **Merkle Root (SHA-256):** `30d318e6e0b37b4ed9c1177a0cf8c509bd472cbd5309fd5b7fee54c832afd3b4`
- **Manifest SHA-256:** `332f7c14aacfc98edc07c1e00773b1cfd3c845b54a01094cb2782682b4c20328`
- **Energy Model:** Transparent CPU-time proxy (`time.process_time() * 15W` single-core TDP).

## Quickstart
```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -v
PYTHONPATH=src python -m axioreth_robotics_bench.runner
```
