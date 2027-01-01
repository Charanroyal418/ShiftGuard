"""Phase 5 predictive uncertainty estimation (entropy, margins, confidence, optional ensemble disagreement)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import roc_auc_score

EPS = 1e-12


def binary_predictive_entropy(pos_probs: np.ndarray) -> dict[str, np.ndarray]:
    """Compute H(p) = -p log(p) - (1-p) log(1-p) with safe zero-probability clipping."""
    p = np.clip(np.asarray(pos_probs, dtype=float), EPS, 1.0 - EPS)
    entropy_nats = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    entropy_norm = entropy_nats / np.log(2.0)  # Normalized cleanly into [0, 1]
    max_prob = np.maximum(p, 1.0 - p)
    margin = np.abs(2.0 * p - 1.0)
    return {
        "entropy_nats": entropy_nats,
        "entropy_norm": np.clip(entropy_norm, 0.0, 1.0),
        "max_prob": max_prob,
        "margin": margin,
    }


def multiclass_predictive_entropy(proba_matrix: np.ndarray) -> dict[str, np.ndarray]:
    """Compute H(p) = -sum_i p_i log(p_i) and top-2 probability margin."""
    probs = np.clip(np.asarray(proba_matrix, dtype=float), EPS, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    entropy_nats = -np.sum(probs * np.log(probs), axis=1)
    max_ent = np.log(max(probs.shape[1], 2))
    sorted_p = np.sort(probs, axis=1)
    max_prob = sorted_p[:, -1]
    second_prob = sorted_p[:, -2] if probs.shape[1] >= 2 else np.zeros(len(probs))
    return {
        "entropy_nats": entropy_nats,
        "entropy_norm": np.clip(entropy_nats / max_ent, 0.0, 1.0),
        "max_prob": max_prob,
        "margin": max_prob - second_prob,
    }


def train_bootstrap_ensemble(
    base_estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_members: int = 5,
    random_state: int = 42,
    train_groups: np.ndarray | None = None,
) -> list[Any]:
    """Train bagged ensemble clones strictly on X_train to quantify model predictive variance."""
    rng = np.random.default_rng(random_state)
    yt = np.asarray(y_train, dtype=int)
    members: list[Any] = []
    n = len(yt)

    for m in range(n_members):
        if train_groups is not None:
            unique_g = np.unique(train_groups)
            sampled_g = rng.choice(unique_g, size=len(unique_g), replace=True)
            g_to_idx: dict[Any, np.ndarray] = {}
            for idx_pos, g in enumerate(train_groups):
                g_to_idx.setdefault(g, [])
                g_to_idx[g].append(idx_pos)
            idx = np.concatenate([np.asarray(g_to_idx[g], dtype=int) for g in sampled_g])
        else:
            idx = rng.integers(0, n, size=n)

        # Ensure both classes exist in bootstrap draw
        if len(np.unique(yt[idx])) < 2:
            idx = np.arange(n)

        est = clone(base_estimator)
        if hasattr(est, "random_state"):
            est.set_params(random_state=random_state + 100 + m)
        est.fit(X_train[idx], yt[idx])
        members.append(est)
    return members


def compute_ensemble_disagreement(members: list[Any], X: np.ndarray) -> dict[str, np.ndarray]:
    """Compute cross-member probability variance and binary prediction disagreement rate."""
    if not members:
        raise ValueError("Ensemble members list cannot be empty.")
    member_probs = []
    member_preds = []
    for est in members:
        if hasattr(est, "predict_proba"):
            p = est.predict_proba(X)[:, 1]
        elif hasattr(est, "decision_function"):
            d = np.clip(est.decision_function(X), -50.0, 50.0)
            p = 1.0 / (1.0 + np.exp(-d))
        else:
            p = est.predict(X).astype(float)
        member_probs.append(p)
        member_preds.append((p >= 0.5).astype(float))

    prob_stack = np.vstack(member_probs)  # shape (n_members, n_samples)
    pred_stack = np.vstack(member_preds)
    mean_p = np.mean(prob_stack, axis=0)
    std_p = np.std(prob_stack, axis=0)
    var_p = np.var(prob_stack, axis=0)
    disagreement_rate = 1.0 - np.maximum(np.mean(pred_stack, axis=0), 1.0 - np.mean(pred_stack, axis=0))
    return {
        "ensemble_mean_prob": mean_p,
        "ensemble_std": std_p,
        "ensemble_variance": var_p,
        "ensemble_disagreement_rate": disagreement_rate,
    }


def compute_native_ensemble_uncertainty(estimator: Any, X: np.ndarray) -> dict[str, np.ndarray | int] | None:
    """Compute structural member probability variance and label disagreement without retraining."""
    X_arr = np.asarray(X)
    sub_estimators: list[Any] | None = None
    weights: list[float] | None = None

    if isinstance(estimator, VotingClassifier) and getattr(estimator, "estimators_", None):
        sub_estimators = list(estimator.estimators_)
        raw_w = getattr(estimator, "weights", None)
        if raw_w is not None and len(raw_w) == len(sub_estimators):
            weights = [float(w) for w in raw_w]
    elif isinstance(estimator, (RandomForestClassifier, ExtraTreesClassifier)) and getattr(estimator, "estimators_", None):
        sub_estimators = list(estimator.estimators_)

    if not sub_estimators or len(sub_estimators) < 2:
        return None

    member_probs = []
    member_preds = []
    for est in sub_estimators:
        if hasattr(est, "predict_proba"):
            p = est.predict_proba(X_arr)[:, 1]
        elif hasattr(est, "decision_function"):
            d = np.clip(est.decision_function(X_arr), -50.0, 50.0)
            p = 1.0 / (1.0 + np.exp(-d))
        else:
            p = est.predict(X_arr).astype(float)
        member_probs.append(np.asarray(p, dtype=float))
        member_preds.append((np.asarray(p, dtype=float) >= 0.5).astype(float))

    prob_stack = np.vstack(member_probs)
    pred_stack = np.vstack(member_preds)
    if weights is not None:
        w_arr = np.asarray(weights, dtype=float)
        w_arr = w_arr / max(float(w_arr.sum()), EPS)
        mean_p = np.average(prob_stack, axis=0, weights=w_arr)
        var_p = np.average((prob_stack - mean_p) ** 2, axis=0, weights=w_arr)
        std_p = np.sqrt(np.maximum(var_p, 0.0))
    else:
        mean_p = np.mean(prob_stack, axis=0)
        var_p = np.var(prob_stack, axis=0)
        std_p = np.std(prob_stack, axis=0)

    pos_vote_frac = np.mean(pred_stack, axis=0)
    disagreement_rate = 1.0 - np.maximum(pos_vote_frac, 1.0 - pos_vote_frac)
    return {
        "n_members": len(sub_estimators),
        "ensemble_mean_prob": mean_p,
        "ensemble_std": std_p,
        "ensemble_variance": var_p,
        "ensemble_disagreement_rate": disagreement_rate,
    }


def summarize_uncertainty_distributions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    calibrated_probs: np.ndarray,
) -> dict[str, Any]:
    """Compare uncertainty scores between correct and incorrect predictions and quantify error-detection skill."""
    u = binary_predictive_entropy(calibrated_probs)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    correct = yt == yp
    err = ~correct
    err_int = err.astype(int)

    err_auroc: float | None = None
    err_spearman: float | None = None
    if len(np.unique(err_int)) == 2:
        try:
            err_auroc = round(float(roc_auc_score(err_int, u["entropy_norm"])), 4)
        except ValueError:
            err_auroc = None
        if np.std(u["entropy_norm"]) > 1e-12:
            sp_val = float(spearmanr(u["entropy_norm"], err_int).statistic)
            err_spearman = None if np.isnan(sp_val) else round(sp_val, 4)

    return {
        "n_samples": int(len(yt)),
        "mean_entropy_norm_all": round(float(np.mean(u["entropy_norm"])), 4),
        "mean_entropy_norm_correct": round(float(np.mean(u["entropy_norm"][correct])), 4) if correct.any() else None,
        "mean_entropy_norm_errors": round(float(np.mean(u["entropy_norm"][err])), 4) if err.any() else None,
        "mean_max_prob_all": round(float(np.mean(u["max_prob"])), 4),
        "mean_confidence_uncertainty_all": round(float(np.mean(1.0 - u["max_prob"])), 4),
        "mean_margin_all": round(float(np.mean(u["margin"])), 4),
        "error_uncertainty_auroc": err_auroc,
        "error_uncertainty_spearman": err_spearman,
    }
