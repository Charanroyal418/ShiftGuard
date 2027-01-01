"""Phase 5 OOD detection, input quality checks, and structured ECG signal quality assessment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class OODDetectorBundle:
    """Training-fitted OOD detectors with thresholds calibrated strictly on validation data."""

    task_id: str
    mahalanobis_location: np.ndarray
    mahalanobis_precision: np.ndarray
    mahalanobis_threshold: float
    iso_forest: IsolationForest
    iso_threshold: float
    val_mahalanobis_quantile: float
    feature_bounds_train: dict[str, tuple[float, float]]

    def score_mahalanobis(self, X: np.ndarray) -> np.ndarray:
        diff = np.asarray(X, dtype=float) - self.mahalanobis_location
        # Squared regularized Mahalanobis distance
        left = diff @ self.mahalanobis_precision
        d2 = np.sum(left * diff, axis=1)
        return np.sqrt(np.maximum(d2, 0.0))

    def score_isolation_forest(self, X: np.ndarray) -> np.ndarray:
        # Higher score means more anomalous / out-of-distribution
        return -self.iso_forest.score_samples(np.asarray(X, dtype=float))

    def detect(self, X: np.ndarray) -> dict[str, np.ndarray]:
        m_dist = self.score_mahalanobis(X)
        i_score = self.score_isolation_forest(X)
        is_ood_maha = m_dist > self.mahalanobis_threshold
        is_ood_iso = i_score > self.iso_threshold
        # Severe univariate/multivariate shift safeguard: catch records >= 1.5x validation Mahalanobis cutoff
        is_ood_severe_maha = m_dist > (1.5 * self.mahalanobis_threshold)
        combined_score = 0.5 * (m_dist / max(float(self.mahalanobis_threshold), 1e-6)) + 0.5 * (
            i_score / max(abs(float(self.iso_threshold)), 1e-6)
        )
        is_ood_dual = is_ood_maha & is_ood_iso
        return {
            "mahalanobis_distance": m_dist,
            "isolation_forest_score": i_score,
            "combined_ood_score": combined_score,
            "is_ood_mahalanobis": is_ood_maha,
            "is_ood_isolation_forest": is_ood_iso,
            "is_ood_severe_mahalanobis": is_ood_severe_maha,
            "is_ood_combined": is_ood_dual | is_ood_severe_maha,
        }


def fit_ood_detectors(
    task_id: str,
    X_train: np.ndarray,
    X_val: np.ndarray,
    feature_names: list[str],
    maha_quantile: float = 0.95,
    iso_quantile: float = 0.95,
    random_state: int = 42,
) -> OODDetectorBundle:
    """Fit LedoitWolf Mahalanobis + IsolationForest strictly on X_train; tune thresholds strictly on X_val."""
    X_tr = np.asarray(X_train, dtype=float)
    X_va = np.asarray(X_val, dtype=float)

    lw = LedoitWolf(assume_centered=False)
    lw.fit(X_tr)

    iso = IsolationForest(n_estimators=150, contamination="auto", random_state=random_state, n_jobs=1)
    iso.fit(X_tr)

    bounds = {}
    for idx, fname in enumerate(feature_names):
        col = X_tr[:, idx]
        bounds[fname] = (round(float(np.min(col)), 4), round(float(np.max(col)), 4))

    bundle = OODDetectorBundle(
        task_id=task_id,
        mahalanobis_location=lw.location_,
        mahalanobis_precision=lw.precision_,
        mahalanobis_threshold=float("inf"),
        iso_forest=iso,
        iso_threshold=float("inf"),
        val_mahalanobis_quantile=maha_quantile,
        feature_bounds_train=bounds,
    )

    val_maha = bundle.score_mahalanobis(X_va)
    val_iso = bundle.score_isolation_forest(X_va)
    bundle.mahalanobis_threshold = round(float(np.quantile(val_maha, maha_quantile)), 6)
    bundle.iso_threshold = round(float(np.quantile(val_iso, iso_quantile)), 6)
    return bundle


def assess_ood_threshold_stability(
    ood_detector: OODDetectorBundle,
    X_val: np.ndarray,
    maha_quantile: float = 0.95,
    iso_quantile: float = 0.95,
    n_bootstrap: int = 200,
    random_state: int = 42,
) -> dict[str, Any]:
    """Quantify validation-only threshold bootstrap stability (zero test data leakage)."""
    X_va = np.asarray(X_val, dtype=float)
    if len(X_va) < 5:
        return {"status": "insufficient_val_samples", "n_val": int(len(X_va))}
    rng = np.random.default_rng(random_state)
    val_maha = ood_detector.score_mahalanobis(X_va)
    val_iso = ood_detector.score_isolation_forest(X_va)
    m_boots = np.empty(n_bootstrap, dtype=float)
    i_boots = np.empty(n_bootstrap, dtype=float)
    n = len(X_va)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        m_boots[b] = float(np.quantile(val_maha[idx], maha_quantile))
        i_boots[b] = float(np.quantile(val_iso[idx], iso_quantile))
    return {
        "n_val": int(n),
        "n_bootstrap": int(n_bootstrap),
        "mahalanobis_threshold_mean": round(float(np.mean(m_boots)), 4),
        "mahalanobis_threshold_std": round(float(np.std(m_boots)), 4),
        "mahalanobis_threshold_ci95": [round(float(np.quantile(m_boots, 0.025)), 4), round(float(np.quantile(m_boots, 0.975)), 4)],
        "isolation_forest_threshold_mean": round(float(np.mean(i_boots)), 4),
        "isolation_forest_threshold_std": round(float(np.std(i_boots)), 4),
        "isolation_forest_threshold_ci95": [round(float(np.quantile(i_boots, 0.025)), 4), round(float(np.quantile(i_boots, 0.975)), 4)],
    }


def evaluate_ood_separation(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    threshold: float,
    shift_label: str,
    id_flags: np.ndarray | None = None,
    ood_flags: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute OOD AUROC, Average Precision, TPR, FPR, FNR, and TNR against held-out ID scores."""
    id_s = np.asarray(id_scores, dtype=float)
    ood_s = np.asarray(ood_scores, dtype=float)
    y_true = np.concatenate([np.zeros(len(id_s), dtype=int), np.ones(len(ood_s), dtype=int)])
    scores = np.concatenate([id_s, ood_s])

    auroc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None
    ap = float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None
    id_trig = np.asarray(id_flags, dtype=bool) if id_flags is not None else (id_s > threshold)
    ood_trig = np.asarray(ood_flags, dtype=bool) if ood_flags is not None else (ood_s > threshold)
    fpr = float(id_trig.mean()) if len(id_trig) else None
    tpr = float(ood_trig.mean()) if len(ood_trig) else None
    fnr = (1.0 - tpr) if tpr is not None else None
    tnr = (1.0 - fpr) if fpr is not None else None

    return {
        "shift_label": shift_label,
        "n_in_distribution": int(len(id_s)),
        "n_ood": int(len(ood_s)),
        "threshold": round(float(threshold), 6),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "average_precision": round(ap, 4) if ap is not None else None,
        "false_positive_rate_id": round(fpr, 4) if fpr is not None else None,
        "true_negative_rate_id": round(tnr, 4) if tnr is not None else None,
        "true_positive_rate_ood": round(tpr, 4) if tpr is not None else None,
        "false_negative_rate_ood": round(fnr, 4) if fnr is not None else None,
    }


def assess_raw_input_quality(
    df_row_or_batch: pd.DataFrame,
    raw_input_columns: list[str],
    task_id: str,
    max_missing_fraction: float = 0.35,
    max_ecg_noise_flags: int = 2,
) -> list[dict[str, Any]]:
    """Evaluate raw record schema, physiological plausibility, missingness, and ECG quality flags."""
    missing_cols = [c for c in raw_input_columns if c not in df_row_or_batch.columns]
    if missing_cols:
        raise ValueError(f"Missing required raw clinical features: {missing_cols}")

    ecg_noise_cols = ("flag_baseline_drift", "flag_static_noise", "flag_burst_noise", "flag_electrodes_problems")
    results: list[dict[str, Any]] = []

    for idx in range(len(df_row_or_batch)):
        row = df_row_or_batch.iloc[idx]
        reasons: list[str] = []
        sub = row[raw_input_columns]
        miss_frac = float(sub.isna().mean()) if len(raw_input_columns) else 0.0

        if miss_frac > max_missing_fraction:
            reasons.append("MISSING_REQUIRED_FEATURES")

        # Hard physiological impossibility bounds (not mere statistical extremes)
        hard_invalid = False
        _phys_bounds: tuple[tuple[tuple[str, ...], float, float], ...] = (
            (("age", "Age", "age_at_heart_attack"), 10.0, 120.0),
            (("trestbps", "BP"), 20.0, 320.0),
            (("chol",), 10.0, 1200.0),
            (("thalach", "PR"), 20.0, 260.0),
            (("oldpeak",), -3.0, 15.0),
            (("BMI",), 8.0, 100.0),
            (("EF-TTE",), 1.0, 95.0),
            (("epss",), 0.0, 80.0),
            (("lvdd",), 0.5, 20.0),
            (("HR__Global",), 15.0, 320.0),
            (("HB",), 1.0, 25.0),
            (("WBC",), 0.1, 500000.0),  # Supports both 10^3/uL and cells/mm3 units
        )
        for cols, lo_b, hi_b in _phys_bounds:
            for cname in cols:
                if cname in row.index and pd.notna(row[cname]):
                    try:
                        val = float(row[cname])
                        if val < lo_b or val > hi_b or not np.isfinite(val):
                            hard_invalid = True
                    except (TypeError, ValueError):
                        hard_invalid = True

        if hard_invalid:
            reasons.append("INVALID_INPUT")

        ecg_noise_count = 0
        if "ecg" in task_id.lower():
            for flag_c in ecg_noise_cols:
                if flag_c in row.index and pd.notna(row[flag_c]):
                    try:
                        ecg_noise_count += int(float(row[flag_c]) > 0)
                    except (TypeError, ValueError):
                        pass
            if ecg_noise_count > max_ecg_noise_flags:
                reasons.append("LOW_SIGNAL_QUALITY")

        status = "PASS" if not reasons else ("INVALID" if "INVALID_INPUT" in reasons else "FLAGGED")
        missing_cols_in_row = [str(col) for col in raw_input_columns if pd.isna(row[col])]
        results.append(
            {
                "input_quality_status": status,
                "missing_fraction": round(miss_frac, 4),
                "missing_count": len(missing_cols_in_row),
                "expected_feature_count": len(raw_input_columns),
                "missing_features": missing_cols_in_row,
                "ecg_noise_flag_count": ecg_noise_count,
                "quality_reasons": reasons,
            }
        )
    return results
