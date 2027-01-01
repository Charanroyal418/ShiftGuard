"""Phase 5 probability calibration methods and calibration evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


EPS = 1e-12


def _clip_probs(probs: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=float), EPS, 1.0 - EPS)


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    p = _clip_probs(probs)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_binary_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute uniform-width Expected Calibration Error (ECE) on confidence max(p, 1-p) and positive prob."""
    yt = np.asarray(y_true, dtype=int)
    p = _clip_probs(y_prob)
    conf = np.maximum(p, 1.0 - p)
    pred = (p >= 0.5).astype(int)
    correct = (pred == yt).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_conf = 0.0
    ece_pos = 0.0
    pos_bins: list[dict[str, Any]] = []
    n = max(len(yt), 1)

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask_c = (conf >= lo) & (conf <= hi)
            mask_p = (p >= lo) & (p <= hi)
        else:
            mask_c = (conf >= lo) & (conf < hi)
            mask_p = (p >= lo) & (p < hi)

        cnt_c = int(mask_c.sum())
        if cnt_c > 0:
            ece_conf += (cnt_c / n) * abs(float(correct[mask_c].mean()) - float(conf[mask_c].mean()))

        cnt_p = int(mask_p.sum())
        if cnt_p > 0:
            frac_pos = float(yt[mask_p].mean())
            mean_p = float(p[mask_p].mean())
            ece_pos += (cnt_p / n) * abs(frac_pos - mean_p)
        else:
            frac_pos = None
            mean_p = None
        pos_bins.append(
            {
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": cnt_p,
                "mean_pred_prob": round(mean_p, 4) if mean_p is not None else None,
                "empirical_positive_rate": round(frac_pos, 4) if frac_pos is not None else None,
            }
        )

    return {
        "n_bins": n_bins,
        "binning": "uniform_width_0_to_1",
        "ece_confidence": round(float(ece_conf), 6),
        "ece_positive_class": round(float(ece_pos), 6),
        "reliability_bins": pos_bins,
    }


def evaluate_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate Brier score, log loss, and ECE cleanly on probability estimates."""
    yt = np.asarray(y_true, dtype=int)
    p = _clip_probs(y_prob)
    ece_info = compute_binary_ece(yt, p, n_bins=n_bins)
    ll = float(log_loss(yt, np.column_stack([1.0 - p, p]), labels=[0, 1]))
    brier = float(brier_score_loss(yt, p))
    return {
        "n_samples": int(len(yt)),
        "brier_score": round(brier, 6),
        "log_loss": round(ll, 6),
        "ece_confidence": ece_info["ece_confidence"],
        "ece_positive_class": ece_info["ece_positive_class"],
        "reliability_bins": ece_info["reliability_bins"],
    }


def evaluate_multiclass_calibration(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate multiclass Brier score, log loss, and top-label confidence ECE."""
    yt = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(y_proba, dtype=float), EPS, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes)[yt]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    ll = float(log_loss(yt, probs, labels=list(range(n_classes))))
    conf = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == yt).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if mask.any():
            ece += (float(mask.sum()) / len(yt)) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return {
        "n_samples": int(len(yt)),
        "method": "top_label_confidence_ece_and_multiclass_brier",
        "brier_score": round(brier, 6),
        "log_loss": round(ll, 6),
        "ece_confidence": round(float(ece), 6),
    }


@dataclass
class BinaryCalibrator:
    """Picklable post-hoc probability calibrator fitted solely on out-of-fold training scores."""

    method_name: str
    fitted_model: Any = None
    temperature: float = 1.0

    def predict_positive_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        s = np.asarray(raw_scores, dtype=float)
        if self.method_name == "uncalibrated":
            return _clip_probs(s)
        if self.method_name == "platt_sigmoid":
            logits = _probs_to_logits(s).reshape(-1, 1)
            return _clip_probs(self.fitted_model.predict_proba(logits)[:, 1])
        if self.method_name == "isotonic":
            return _clip_probs(self.fitted_model.predict(s))
        if self.method_name == "temperature_scaling":
            logits = _probs_to_logits(s)
            return _clip_probs(_sigmoid(logits / max(self.temperature, 1e-3)))
        raise ValueError(f"Unknown calibration method '{self.method_name}'.")


def compute_oof_training_scores(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_folds: int = 3,
    train_groups: np.ndarray | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Generate clean out-of-fold scores strictly inside X_train without refitting final estimator."""
    yt = np.asarray(y_train, dtype=int)
    min_cls = int(min((yt == 0).sum(), (yt == 1).sum()))
    k = max(2, min(n_folds, min_cls))
    if train_groups is not None and len(np.unique(train_groups)) >= k:
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=random_state)
        splits = list(cv.split(X_train, yt, groups=train_groups))
    else:
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
        splits = list(cv.split(X_train, yt))

    oof = np.zeros(len(yt), dtype=float)
    for tr_idx, hold_idx in splits:
        fold_est = clone(estimator)
        fold_est.fit(X_train[tr_idx], yt[tr_idx])
        if hasattr(fold_est, "predict_proba"):
            oof[hold_idx] = fold_est.predict_proba(X_train[hold_idx])[:, 1]
        elif hasattr(fold_est, "decision_function"):
            oof[hold_idx] = _sigmoid(fold_est.decision_function(X_train[hold_idx]))
        else:
            oof[hold_idx] = fold_est.predict(X_train[hold_idx])
    return oof


def fit_and_compare_calibrators(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    val_raw_scores: np.ndarray,
    y_val: np.ndarray,
    oof_cv_folds: int = 3,
    min_samples_for_isotonic: int = 100,
    n_ece_bins: int = 10,
    train_groups: np.ndarray | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit calibrators on OOF(train) ONLY, compare on validation, and select best without test leakage."""
    yt = np.asarray(y_train, dtype=int)
    min_cls = int(min((yt == 0).sum(), (yt == 1).sum())) if len(yt) else 0
    # Use 5 OOF folds for compact cohorts (< 600 train rows) when minority support permits for smoother OOF scores
    eff_folds = max(int(oof_cv_folds), 5) if (len(yt) < 600 and min_cls >= 15 and train_groups is None) else int(oof_cv_folds)
    oof_scores = compute_oof_training_scores(
        estimator,
        X_train,
        y_train,
        n_folds=eff_folds,
        train_groups=train_groups,
        random_state=random_state,
    )
    calibrators: dict[str, BinaryCalibrator] = {"uncalibrated": BinaryCalibrator(method_name="uncalibrated")}

    # 1. Mildly regularized Platt / Sigmoid calibration on OOF logits (prevents small-n slope blowup)
    if len(np.unique(yt)) == 2 and len(np.unique(oof_scores)) > 1:
        lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000)
        lr.fit(_probs_to_logits(oof_scores).reshape(-1, 1), yt)
        calibrators["platt_sigmoid"] = BinaryCalibrator(method_name="platt_sigmoid", fitted_model=lr)

        # 2. Temperature scaling on OOF logits
        oof_logits = _probs_to_logits(oof_scores)

        def _nll(temp: float) -> float:
            p_t = _clip_probs(_sigmoid(oof_logits / temp))
            return float(-np.mean(yt * np.log(p_t) + (1 - yt) * np.log(1.0 - p_t)))

        opt = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
        calibrators["temperature_scaling"] = BinaryCalibrator(
            method_name="temperature_scaling", temperature=float(opt.x)
        )

    # 3. Isotonic regression only when sufficient training AND validation samples exist
    isotonic_eligible = (
        len(yt) >= min_samples_for_isotonic
        and len(y_val) >= 35
        and len(np.unique(oof_scores)) > 8
    )
    if isotonic_eligible:
        iso = IsotonicRegression(y_min=EPS, y_max=1.0 - EPS, out_of_bounds="clip")
        iso.fit(oof_scores, yt)
        calibrators["isotonic"] = BinaryCalibrator(method_name="isotonic", fitted_model=iso)

    val_comparisons: dict[str, Any] = {}
    for cname, cal in calibrators.items():
        val_p = cal.predict_positive_proba(val_raw_scores)
        val_comparisons[cname] = evaluate_calibration_metrics(y_val, val_p, n_bins=n_ece_bins)

    # Select calibrator strictly on validation Brier score, guarding small validation sets (n < 100)
    # against overfitting Platt/temperature scaling/isotonic without meaningful validation improvement.
    best_name = min(
        val_comparisons.keys(),
        key=lambda k: (val_comparisons[k]["brier_score"], val_comparisons[k]["ece_positive_class"]),
    )
    if len(y_val) < 100 and best_name != "uncalibrated":
        uncal = val_comparisons["uncalibrated"]
        best_m = val_comparisons[best_name]
        brier_gain = float(uncal["brier_score"]) - float(best_m["brier_score"])
        min_req_gain = 0.015 if len(y_val) < 25 else 0.005
        ece_worsened = float(best_m["ece_positive_class"]) > float(uncal["ece_positive_class"]) + 0.02
        if brier_gain < min_req_gain or ece_worsened:
            best_name = "uncalibrated"
    return {
        "protocol": "calibrators_fitted_on_train_oof_only_evaluated_and_selected_on_validation",
        "oof_samples": int(len(yt)),
        "oof_folds_used": eff_folds,
        "isotonic_eligible": isotonic_eligible,
        "selected_method": best_name,
        "selected_calibrator": calibrators[best_name],
        "all_calibrators": calibrators,
        "validation_comparison": val_comparisons,
    }
