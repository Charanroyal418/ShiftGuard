"""Tests for Phase 3 ML optimization, calibration non-degradation guard, bounded thresholds & compatibility."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from model_optimization.phase3_optimiser import _select_bounded_threshold
from reliability_experiments.calibration import fit_and_compare_calibrators


def test_small_validation_calibration_guard_prevents_brier_or_ece_degradation() -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(80, 4))
    y_tr = (X_tr[:, 0] + 0.5 * rng.normal(size=80) > 0).astype(int)
    est = LogisticRegression(C=0.5, random_state=42).fit(X_tr, y_tr)

    # Small validation split (n=15 < 100) where uncalibrated probabilities already match well
    X_val = rng.normal(size=(15, 4))
    y_val = (X_val[:, 0] > 0).astype(int)
    val_probs = est.predict_proba(X_val)[:, 1]

    cal_res = fit_and_compare_calibrators(est, X_tr, y_tr, val_probs, y_val, oof_cv_folds=3, min_samples_for_isotonic=100)
    selected = cal_res["selected_method"]
    val_cmp = cal_res["validation_comparison"]
    if selected != "uncalibrated":
        assert val_cmp["uncalibrated"]["brier_score"] - val_cmp[selected]["brier_score"] >= 0.005
        assert val_cmp[selected]["ece_positive_class"] <= val_cmp["uncalibrated"]["ece_positive_class"] + 0.02


def test_tiny_cohort_threshold_stays_bounded_against_extreme_overfitting() -> None:
    y_val = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    val_probs = np.array([0.05, 0.10, 0.11, 0.25, 0.35, 0.40, 0.45, 0.12, 0.65, 0.75, 0.85])
    thr = _select_bounded_threshold(y_val, val_probs, min_sens=0.75, is_tiny=True)
    assert 0.30 <= thr["selected_threshold"] <= 0.70
