"""Robotics generalization-stress perturbation transforms and dataset loaders."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def load_ur5e_public_sample(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real public UR5e collaborative robot dynamics windows (x: 66 inputs, y: 30 targets, fault label)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw["rows"]
    X = np.array([r["x"] for r in rows], dtype=np.float64)
    Y = np.array([r["y"] for r in rows], dtype=np.float64)
    fault = np.array([0 if r["fault"] in (None, False, 0, "none", "normal", "") else 1 for r in rows], dtype=np.int32)
    return X, Y, fault


def generate_6dof_stress_dataset(n_train: int = 1200, n_test: int = 1200, fault_rate: float = 0.15, seed: int = 42):
    """Deterministic 6-DOF robot joint dynamics benchmark (torque, velocity, current, temp -> residual targets)."""
    rng = np.random.default_rng(seed)
    n_in, n_out = 24, 12
    # True underlying coupled linear-nonlinear dynamics matrix
    W = rng.normal(0.0, 0.35, size=(n_in, n_out))

    def _sample_normal(n: int):
        t = np.linspace(0, 20 * np.pi, n)
        base = np.column_stack([np.sin(t * (1 + 0.1 * k) + k) for k in range(n_in)])
        X = base + rng.normal(0.0, 0.18, size=(n, n_in))
        Y = X @ W + 0.08 * np.sin(X[:, :n_out]) + rng.normal(0.0, 0.08, size=(n, n_out))
        return X, Y

    X_tr, Y_tr = _sample_normal(n_train)
    X_te, Y_te = _sample_normal(n_test)
    labels = np.zeros(n_test, dtype=np.int32)
    n_fault = int(n_test * fault_rate)
    fault_idx = rng.choice(n_test, size=n_fault, replace=False)
    labels[fault_idx] = 1
    # Inject realistic payload/collision/actuator-slip faults in target dynamics
    for idx in fault_idx:
        ftype = idx % 3
        if ftype == 0:  # payload shift across torque channels
            Y_te[idx, :6] += rng.normal(1.15, 0.25, size=6)
        elif ftype == 1:  # actuator slip / transient spike
            Y_te[idx, 6:] -= rng.normal(1.35, 0.3, size=6)
        else:  # coupled cross-axis resonance
            Y_te[idx] += rng.normal(0.0, 0.95, size=n_out)
    return X_tr, Y_tr, X_te, Y_te, labels


def apply_stress_regime(X: np.ndarray, Y: np.ndarray, regime: str, seed: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """Apply reproducible OOD stress perturbations without touching ground-truth fault labels."""
    rng = np.random.default_rng(seed)
    Xs = X.copy()
    Ys = Y.copy()
    if regime == "clean":
        return Xs, Ys
    if regime == "ood_noise":
        # Heavy-tailed OOD sensor noise + 2% impulse spikes on inputs
        scale = np.std(Xs, axis=0, keepdims=True) + 1e-6
        Xs += rng.normal(0.0, 0.25 * scale, size=Xs.shape)
        mask = rng.random(Xs.shape) < 0.02
        Xs[mask] += rng.normal(0.0, 3.0, size=int(mask.sum()))
        return Xs, Ys
    if regime == "sensor_dropout_20pct":
        # 20% random input channel dropout replaced with channel median (simulating packet loss)
        med = np.median(Xs, axis=0, keepdims=True)
        mask = rng.random(Xs.shape) < 0.20
        Xs = np.where(mask, med, Xs)
        return Xs, Ys
    if regime == "thermal_drift":
        # Progressive linear thermal/calibration drift across time
        drift = np.linspace(0.0, 0.45, Xs.shape[0])[:, None]
        scale = np.std(Xs, axis=0, keepdims=True) + 1e-6
        Xs += drift * scale
        return Xs, Ys
    if regime == "combined_severe":
        Xs, Ys = apply_stress_regime(Xs, Ys, "ood_noise", seed=seed + 1)
        Xs, Ys = apply_stress_regime(Xs, Ys, "sensor_dropout_20pct", seed=seed + 2)
        Xs, Ys = apply_stress_regime(Xs, Ys, "thermal_drift", seed=seed + 3)
        return Xs, Ys
    raise ValueError(f"Unknown stress regime: {regime}")
