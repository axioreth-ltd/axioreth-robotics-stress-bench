"""Main reproducible benchmark runner with 95% bootstrap CIs, ACI conformal calibration, CPU energy model, and SHA-256 manifest."""
from __future__ import annotations
import json
import platform
import time
import tracemalloc
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from .conformal import evaluate_conformal_calibration
from .detectors import AxiorethKalmanEIV, AxiorethPublicRobustResidual, BaselineWrapper
from .merkle import build_manifest
from .stress import apply_stress_regime, generate_6dof_stress_dataset, load_ur5e_public_sample

CPU_CORE_TDP_WATTS = 15.0
STRESS_REGIMES = ["clean", "ood_noise", "sensor_dropout_20pct", "thermal_drift", "combined_severe"]
DETECTORS = [
    "AxiorethKalmanEIV",
    "AxiorethPublicRobustResidual",
    "IsolationForest",
    "LocalOutlierFactor",
    "OneClassSVM",
    "PCA-Reconstruction",
]


def bootstrap_ci(y_true: np.ndarray, y_score: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    point = float(metric_fn(y_true, y_score))
    n = len(y_true)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(metric_fn(yt, y_score[idx])))
    if not vals:
        return point, point, point
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(point, 4), round(float(lo), 4), round(float(hi), 4)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    qs = np.quantile(scores, np.linspace(0.50, 0.98, 49))
    best_t, best_f = float(qs[0]), -1.0
    for q in qs:
        f = f1_score(y_true, (scores >= q).astype(int), zero_division=0)
        if f > best_f:
            best_f = f
            best_t = float(q)
    return best_t


def _make_detector(name: str):
    if name == "AxiorethKalmanEIV":
        return AxiorethKalmanEIV()
    if name == "AxiorethPublicRobustResidual":
        return AxiorethPublicRobustResidual()
    return BaselineWrapper(name)


def evaluate_detector(name: str, X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, Y_te: np.ndarray, y_true: np.ndarray, n_boot: int = 1000):
    # Split training normal data 75% fit / 25% held-out conformal calibration
    cal_split = max(10, int(len(X_tr) * 0.75))
    X_fit, Y_fit = X_tr[:cal_split], Y_tr[:cal_split]
    X_cal, Y_cal = X_tr[cal_split:], Y_tr[cal_split:]

    det = _make_detector(name)
    t_fit0 = time.perf_counter()
    det.fit(X_fit, Y_fit)
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0
    cal_scores = det.score(X_cal, Y_cal) if len(X_cal) >= 5 else det.score(X_fit, Y_fit)

    tracemalloc.start()
    c0 = time.process_time()
    w0 = time.perf_counter()
    scores = det.score(X_te, Y_te)
    wall_s = max(time.perf_counter() - w0, 1e-9)
    cpu_s = max(time.process_time() - c0, 1e-9)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    thresh = best_f1_threshold(y_true, scores)
    preds = (scores >= thresh).astype(int)

    pr_auc, pr_lo, pr_hi = bootstrap_ci(y_true, scores, average_precision_score, n_boot=n_boot)
    roc_auc = round(float(roc_auc_score(y_true, scores)), 4)
    f1, f1_lo, f1_hi = bootstrap_ci(y_true, preds, lambda yt, yp: f1_score(yt, yp, zero_division=0), n_boot=n_boot)
    prec = round(float(precision_score(y_true, preds, zero_division=0)), 4)
    rec = round(float(recall_score(y_true, preds, zero_division=0)), 4)

    conformal = evaluate_conformal_calibration(cal_scores, scores, y_true, alpha=0.05, gamma=0.02)

    n_win = len(y_true)
    throughput = round(n_win / wall_s, 1)
    latency_ms = round((wall_s * 1000.0) / n_win, 4)
    joules_per_1m = round((cpu_s * CPU_CORE_TDP_WATTS) * (1_000_000.0 / n_win), 2)
    peak_mb = round(peak_bytes / (1024 * 1024), 3)

    return {
        "detector": name,
        "pr_auc": pr_auc,
        "pr_auc_ci95": [pr_lo, pr_hi],
        "roc_auc": roc_auc,
        "f1": f1,
        "f1_ci95": [f1_lo, f1_hi],
        "precision": prec,
        "recall": rec,
        "conformal_alpha05": conformal,
        "throughput_win_s": throughput,
        "latency_ms_win": latency_ms,
        "fit_ms": round(fit_ms, 2),
        "peak_mem_mb": peak_mb,
        "est_cpu_joules_per_1m": joules_per_1m,
    }


def run_all(output_dir: Path, data_dir: Path, n_boot: int = 1000) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    X_tr, Y_tr, X_te_clean, Y_te_clean, y_true = generate_6dof_stress_dataset()
    for regime in STRESS_REGIMES:
        X_te, Y_te = apply_stress_regime(X_te_clean, Y_te_clean, regime)
        for det_name in DETECTORS:
            res = evaluate_detector(det_name, X_tr, Y_tr, X_te, Y_te, y_true, n_boot=n_boot)
            records.append({"id": f"6dof_{regime}_{det_name}", "suite": "6dof_stress", "regime": regime, **res})

    ur_path = data_dir / "ur5e_public_sample.json"
    if ur_path.exists():
        Xu, Yu, fu = load_ur5e_public_sample(ur_path)
        norm_idx = np.where(fu == 0)[0]
        split = max(12, int(len(norm_idx) * 0.6))
        tr_idx = norm_idx[:split]
        te_idx = np.concatenate([norm_idx[split:], np.where(fu == 1)[0]])
        for regime in ["clean", "ood_noise", "sensor_dropout_20pct", "combined_severe"]:
            X_te_u, Y_te_u = apply_stress_regime(Xu[te_idx], Yu[te_idx], regime, seed=202)
            for det_name in DETECTORS:
                res = evaluate_detector(det_name, Xu[tr_idx], Yu[tr_idx], X_te_u, Y_te_u, fu[te_idx], n_boot=n_boot)
                records.append({"id": f"ur5e_{regime}_{det_name}", "suite": "ur5e_public_real", "regime": regime, **res})

    metadata = {
        "benchmark": "AXIORETH Robotics Generalization-Stress Benchmark Suite v2.0.0",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "bootstrap_resamples": n_boot,
        "conformal_method": "Split Conformal + Online Adaptive Conformal Inference (ACI, alpha=0.05, gamma=0.02)",
        "energy_model": f"CPU process_time() * {CPU_CORE_TDP_WATTS}W single-core TDP proxy (CPU-only, $0 GPU)",
        "public_data_attribution": "Includes real public UR5e collaborative robot sample windows as independent public research data; no institutional partnership implied.",
    }
    manifest = build_manifest(records, metadata)
    summary = {"metadata": metadata, "records": records, "merkle_root": manifest["merkle_root"], "manifest_sha256": manifest["manifest_sha256"]}

    (output_dir / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = run_all(root / "results", root / "data", n_boot=1000)
    print(f"Completed {len(out['records'])} evaluations | Merkle root: {out['merkle_root'][:16]}...")
