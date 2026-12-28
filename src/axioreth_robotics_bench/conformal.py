"""Distribution-free Split Conformal and Adaptive Conformal Inference (ACI) for OOD anomaly detection."""
from __future__ import annotations
import bisect
import numpy as np


def split_conformal_threshold(cal_scores: np.ndarray, alpha: float = 0.05) -> float:
    n = len(cal_scores)
    if n == 0:
        return float("inf")
    level = min(1.0, max(0.0, np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(cal_scores, level, method="higher"))


def evaluate_conformal_calibration(
    cal_normal_scores: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    alpha: float = 0.05,
    gamma: float = 0.03,
) -> dict:
    """
    Compare Static Split Conformal vs Online Adaptive Conformal Inference (ACI, Gibbs & Candes 2021)
    under distribution shift. Uses O(log W) sorted sliding window and strictly causal online updates.
    """
    q_static = split_conformal_threshold(cal_normal_scores, alpha=alpha)
    static_preds = (test_scores >= q_static).astype(int)
    norm_mask = test_labels == 0
    fault_mask = test_labels == 1
    static_fpr = float(np.mean(static_preds[norm_mask])) if np.any(norm_mask) else 0.0
    static_tpr = float(np.mean(static_preds[fault_mask])) if np.any(fault_mask) else 0.0
    static_cov = 1.0 - static_fpr

    # Fast O(N log W) online ACI with sliding window of recent scores
    alpha_t = alpha
    max_buf = 250
    init_vals = [float(v) for v in cal_normal_scores[-max_buf:]]
    fifo = list(init_vals)
    sorted_buf = sorted(init_vals)
    aci_preds = np.zeros(len(test_scores), dtype=int)

    for t, s in enumerate(test_scores):
        sf = float(s)
        n = len(sorted_buf)
        idx = min(n - 1, max(0, int(np.ceil((n + 1) * (1.0 - alpha_t))) - 1))
        q_t = sorted_buf[idx]
        flagged = 1 if sf >= q_t else 0
        aci_preds[t] = flagged
        # Causal online ACI update (Gibbs & Candes 2021) — zero test label usage
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - flagged), 0.002, 0.35))
        # Adapt sliding score distribution to benign OOD baseline shift (keep below extreme fault cap)
        if flagged == 0 or sf <= sorted_buf[min(n - 1, int(0.98 * n))]:
            fifo.append(sf)
            bisect.insort(sorted_buf, sf)
            if len(fifo) > max_buf:
                old = fifo.pop(0)
                pos = bisect.bisect_left(sorted_buf, old)
                if pos < len(sorted_buf):
                    sorted_buf.pop(pos)

    aci_fpr = float(np.mean(aci_preds[norm_mask])) if np.any(norm_mask) else 0.0
    aci_tpr = float(np.mean(aci_preds[fault_mask])) if np.any(fault_mask) else 0.0
    aci_cov = 1.0 - aci_fpr

    return {
        "target_alpha": alpha,
        "target_coverage": round(1.0 - alpha, 4),
        "static_conformal_threshold": round(q_static, 4),
        "static_normal_coverage": round(static_cov, 4),
        "static_normal_fpr": round(static_fpr, 4),
        "static_fault_tpr": round(static_tpr, 4),
        "aci_normal_coverage": round(aci_cov, 4),
        "aci_normal_fpr": round(aci_fpr, 4),
        "aci_fault_tpr": round(aci_tpr, 4),
        "coverage_error_static": round(abs(static_cov - (1.0 - alpha)), 4),
        "coverage_error_aci": round(abs(aci_cov - (1.0 - alpha)), 4),
    }
