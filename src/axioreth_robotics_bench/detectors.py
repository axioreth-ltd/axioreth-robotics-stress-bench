"""Public open-source CPU-first reference detectors and scikit-learn baselines."""
from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM


class AxiorethPublicRobustResidual:
    """
    Phase 2A MIT Open-Source CPU-First Reference Detector (v1 baseline).
    Uses RobustScaler + L2-regularised Ridge dynamics predictor + per-channel Median/MAD
    residual scoring with trimmed top-k aggregation.
    """

    def __init__(self, alpha: float = 10.0, top_k_frac: float = 0.25):
        self.alpha = alpha
        self.top_k_frac = top_k_frac
        self.scaler_x = RobustScaler()
        self.model = Ridge(alpha=self.alpha)
        self.med_: np.ndarray | None = None
        self.mad_: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "AxiorethPublicRobustResidual":
        Xs = np.clip(self.scaler_x.fit_transform(X), -8.0, 8.0)
        self.model.fit(Xs, Y)
        res = np.abs(Y - self.model.predict(Xs))
        self.med_ = np.median(res, axis=0)
        mad = np.median(np.abs(res - self.med_), axis=0)
        self.mad_ = np.where(mad > 1e-6, mad, np.std(res, axis=0) + 1e-6)
        return self

    def score(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        assert self.med_ is not None and self.mad_ is not None
        Xs = np.clip(self.scaler_x.transform(X), -8.0, 8.0)
        raw_res = Y - self.model.predict(Xs)
        if raw_res.shape[0] >= 20:
            ewma = np.zeros_like(raw_res)
            alpha_e = 0.03
            ewma[0] = raw_res[0]
            for i in range(1, raw_res.shape[0]):
                ewma[i] = (1.0 - alpha_e) * ewma[i - 1] + alpha_e * np.clip(raw_res[i - 1], -1.5, 1.5)
            raw_res = raw_res - ewma
        res = np.abs(raw_res)
        z = 0.6745 * (res - self.med_) / self.mad_
        k = max(1, int(round(z.shape[1] * self.top_k_frac)))
        part = np.sort(z, axis=1)[:, -k:]
        return np.mean(part, axis=1)


class AxiorethKalmanEIV:
    """
    Phase 2B MIT Open-Source Errors-in-Variables (EIV) Innovation-Normalised Detector (v2, zero proprietary PFX internals).
    Strictly unsupervised on normal training data, combining:
      1. Non-recursive causal 3-tap median impulse & dropout gate on input channels X.
      2. Exact Jacobian-propagated Errors-in-Variables innovation variance:
           Var(r_{t,k}) = sigma_k^2 + sum_j (W_{j,k}^2 * v_in(t, j))
         so sensor-input shocks are down-weighted instead of causing false target residuals.
      3. Causal Huber-EWMA residual drift cancellation + trimmed top-k normalised innovation.
    """

    def __init__(self, alpha: float = 10.0, top_k_frac: float = 0.35, gate: float = 3.2, eiv_scale: float = 0.35, win: int = 3):
        self.alpha = alpha
        self.top_k_frac = top_k_frac
        self.gate = gate
        self.eiv_scale = eiv_scale
        self.win = win
        self.scaler_x = RobustScaler()
        self.model = Ridge(alpha=self.alpha)
        self.d_med_: np.ndarray | None = None
        self.d_mad_: np.ndarray | None = None
        self.W2_: np.ndarray | None = None
        self.med_: np.ndarray | None = None
        self.mad_: np.ndarray | None = None

    def _causal_local_ref(self, Xs: np.ndarray) -> np.ndarray:
        n = Xs.shape[0]
        ref = Xs.copy()
        for t in range(1, n):
            lo = max(0, t - self.win)
            ref[t] = np.median(Xs[lo:t], axis=0)
        return ref

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "AxiorethKalmanEIV":
        Xs = np.clip(self.scaler_x.fit_transform(X), -8.0, 8.0)
        ref = self._causal_local_ref(Xs)
        diff = np.abs(Xs - ref)
        self.d_med_ = np.median(diff, axis=0)
        dmad = np.median(np.abs(diff - self.d_med_), axis=0)
        self.d_mad_ = np.where(dmad > 1e-6, dmad, np.std(diff, axis=0) + 1e-6)

        self.model.fit(Xs, Y)
        self.W2_ = (self.model.coef_.T) ** 2
        res = np.abs(Y - self.model.predict(Xs))
        self.med_ = np.median(res, axis=0)
        mad = np.median(np.abs(res - self.med_), axis=0)
        self.mad_ = np.where(mad > 1e-6, mad, np.std(res, axis=0) + 1e-6)
        return self

    def score(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        assert self.d_med_ is not None and self.d_mad_ is not None and self.W2_ is not None
        assert self.med_ is not None and self.mad_ is not None
        Xs = np.clip(self.scaler_x.transform(X), -8.0, 8.0)
        ref = self._causal_local_ref(Xs)
        diff = np.abs(Xs - ref)
        z_in = 0.6745 * (diff - self.d_med_) / self.d_mad_
        w = np.clip((z_in - self.gate) / 1.5, 0.0, 1.0)
        Xc = (1.0 - w) * Xs + w * ref

        repaired_err = w * (self.d_mad_ / 0.6745) + (1.0 - w) * np.maximum(0.0, z_in - 2.0) * (self.d_mad_ / 0.6745)
        v_in = (repaired_err ** 2) * self.eiv_scale
        base_std = self.mad_ / 0.6745
        innov_std = np.sqrt(base_std ** 2 + v_in @ self.W2_)

        raw_res = Y - self.model.predict(Xc)
        if raw_res.shape[0] >= 20:
            ewma = np.zeros_like(raw_res)
            alpha_e = 0.03
            ewma[0] = raw_res[0]
            for i in range(1, raw_res.shape[0]):
                ewma[i] = (1.0 - alpha_e) * ewma[i - 1] + alpha_e * np.clip(raw_res[i - 1], -1.5, 1.5)
            raw_res = raw_res - ewma
        z = np.maximum(0.0, np.abs(raw_res) - self.med_) / innov_std
        k = max(1, int(round(z.shape[1] * self.top_k_frac)))
        return np.mean(np.sort(z, axis=1)[:, -k:], axis=1)


class BaselineWrapper:
    """Unified interface for scikit-learn anomaly baselines over concatenated [X, Y] telemetry."""

    def __init__(self, name: str, seed: int = 42):
        self.name = name
        self.scaler = RobustScaler()
        if name == "IsolationForest":
            self.est = IsolationForest(n_estimators=150, random_state=seed, n_jobs=1)
        elif name == "LocalOutlierFactor":
            self.est = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1)
        elif name == "OneClassSVM":
            self.est = OneClassSVM(kernel="rbf", nu=0.05)
        elif name == "PCA-Reconstruction":
            self.est = PCA(n_components=0.90, svd_solver="full")
        else:
            raise ValueError(f"Unknown baseline: {name}")

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "BaselineWrapper":
        Z = np.clip(self.scaler.fit_transform(np.hstack([X, Y])), -8.0, 8.0)
        self.est.fit(Z)
        return self

    def score(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        Z = np.clip(self.scaler.transform(np.hstack([X, Y])), -8.0, 8.0)
        if self.name == "PCA-Reconstruction":
            recon = self.est.inverse_transform(self.est.transform(Z))
            return np.mean((Z - recon) ** 2, axis=1)
        return -self.est.score_samples(Z)
