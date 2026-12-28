"""Rigorous Phase 3-11 ML optimization engine: CV + validation selection only, zero test leakage."""

from __future__ import annotations

import importlib.util
import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import LinearSVC, SVC

from model_evaluation.metrics import (
    bootstrap_binary_confidence_intervals,
    compute_binary_metrics,
    select_validation_threshold,
)
from model_evaluation.reporting import generate_phase4_markdown_report
from model_evaluation.visualizations import plot_confusion_matrix_heatmap, plot_roc_and_pr_curves
from model_optimization.audit import capture_baseline_snapshot
from model_optimization.feature_transforms import ClinicalInteractionTransform, CollinearAndArtifactPruner
from model_optimization.saerens_adaptation import saerens_em_prior_adapt
from model_optimization.visualizations import plot_before_after_summary, plot_roc_pr_calibration_threshold
from model_training.artifacts import ShiftGuardModelBundle, load_trained_artifact, save_trained_artifact
from model_training.task_registry import get_task_spec, list_supported_task_ids
from model_training.tracking import LocalExperimentTracker
from model_training.trainer import load_phase4_config, load_task_artifacts


PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    XGBClassifier = None
    HAS_XGB = False

def _probe_optional_classifier(module_name: str, cls_name: str, init_kwargs: dict[str, Any]) -> bool:
    """Verify optional booster works cleanly with installed scikit-learn Pipeline + VotingClassifier."""
    if importlib.util.find_spec(module_name) is None:
        return False
    try:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, cls_name)
        est = VotingClassifier(estimators=[("m", cls(**init_kwargs))], voting="soft")
        rng = np.random.default_rng(42)
        est.fit(rng.normal(size=(16, 4)), np.array([0, 1] * 8))
        return True
    except Exception:
        return False


HAS_LGBM = _probe_optional_classifier("lightgbm", "LGBMClassifier", {"n_estimators": 5, "verbose": -1, "random_state": 42})
HAS_CATBOOST = _probe_optional_classifier("catboost", "CatBoostClassifier", {"iterations": 5, "verbose": 0, "random_seed": 42})
HAS_OPTUNA = importlib.util.find_spec("optuna") is not None


def load_optimization_config(path: Path | None = None) -> dict[str, Any]:
    p = path or (PROJECT_ROOT / "configs" / "phase_optimization.json")
    return json.loads(p.read_text(encoding="utf-8"))


def _build_cv_splits(y_tr: np.ndarray, task_id: str, train_groups: np.ndarray | None, mode_cfg: dict[str, Any], seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    if task_id == "ecg_abnormality_ptbxl" and train_groups is not None:
        splitter = StratifiedGroupKFold(n_splits=int(mode_cfg["ptbxl_cv_folds"]), shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y_tr)), y_tr, groups=train_groups))

    n_splits = min(int(mode_cfg["tabular_cv_folds"]), int(min(np.sum(y_tr == 0), np.sum(y_tr == 1))))
    n_splits = max(n_splits, 3)
    repeats = int(mode_cfg["tabular_cv_repeats"])
    if repeats > 1:
        splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=repeats, random_state=seed)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y_tr)), y_tr))


def _evaluate_cv_stability(
    estimator: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float, float, float]:
    """Compute exact CV mean and std across folds strictly on X_train."""
    from sklearn.base import clone

    aucs: list[float] = []
    bals: list[float] = []
    for tr_idx, va_idx in cv_splits:
        est = clone(estimator)
        est.fit(X_tr[tr_idx], y_tr[tr_idx])
        probs = est.predict_proba(X_tr[va_idx])[:, 1]
        preds = (probs >= 0.50).astype(int)
        if len(np.unique(y_tr[va_idx])) == 2:
            aucs.append(float(roc_auc_score(y_tr[va_idx], probs)))
        bals.append(float(balanced_accuracy_score(y_tr[va_idx], preds)))
    return (
        round(float(np.mean(aucs)), 6) if aucs else 0.5,
        round(float(np.std(aucs)), 6) if aucs else 0.0,
        round(float(np.mean(bals)), 6) if bals else 0.5,
        round(float(np.std(bals)), 6) if bals else 0.0,
    )


def _mi_score_func(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Picklable deterministic mutual-information scorer with fixed random seed."""
    return mutual_info_classif(X, y, random_state=42)


def _tabular_candidate_blueprints(
    task_id: str,
    feat_names: list[str],
    n_train: int,
    pos_ratio: float,
    seed: int,
    n_iter: int,
) -> list[dict[str, Any]]:
    """Build diverse regularized, feature-engineered, and selected pipeline candidates per tabular cohort."""
    n_feats = len(feat_names)
    spw = round((1.0 - pos_ratio) / max(pos_ratio, 1e-3), 3)
    is_tiny = n_train < 80
    drop_miss = task_id == "heart_disease_harmonized_external"

    def _pipe(clf: Any, use_interact: bool = True, selector: str = "prune", k_mi: int = 20) -> Pipeline:
        steps: list[tuple[str, Any]] = [
            ("interact", ClinicalInteractionTransform(task_id, feat_names, enabled=use_interact)),
            ("prune", CollinearAndArtifactPruner(feat_names, corr_threshold=0.94, drop_missing_indicators=drop_miss)),
        ]
        if selector == "robust_scale":
            steps.append(("scale", RobustScaler()))
        elif selector == "mi_k":
            k_eff = min(k_mi, max(4, n_feats - 2))
            steps.append(("select", SelectKBest(_mi_score_func, k=k_eff)))
        elif selector == "rfe":
            k_eff = min(14, max(4, n_feats // 2))
            steps.append(("select", RFE(LogisticRegression(C=0.5, max_iter=2000, random_state=seed), n_features_to_select=k_eff)))
        elif selector == "l1":
            steps.append(("select", SelectFromModel(LogisticRegression(l1_ratio=1, solver="liblinear", C=0.5, random_state=seed, max_iter=2000))))
        steps.append(("clf", clf))
        return Pipeline(steps)

    candidates: list[dict[str, Any]] = [
        {
            "label": "opt_logreg_raw_pruned",
            "model_name": "logistic_regression_raw",
            "estimator": _pipe(LogisticRegression(max_iter=3000, random_state=seed), use_interact=False),
            "param_dist": {"clf__C": [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0], "clf__class_weight": [None, "balanced"]},
            "search": "grid",
        },
        {
            "label": "opt_rf_raw_pruned",
            "model_name": "random_forest_raw",
            "estimator": _pipe(RandomForestClassifier(random_state=seed, n_jobs=1), use_interact=False),
            "param_dist": {
                "clf__n_estimators": [150, 250, 350],
                "clf__max_depth": [3, 4, 6] if is_tiny else [4, 6, 8, 12],
                "clf__min_samples_leaf": [3, 5, 8] if is_tiny else [2, 4, 6],
                "clf__max_features": ["sqrt", 0.5, 0.75],
            },
            "search": "random",
        },
        {
            "label": "opt_rf_rfe_selected",
            "model_name": "random_forest_rfe",
            "estimator": _pipe(RandomForestClassifier(random_state=seed, n_jobs=1), use_interact=True, selector="rfe"),
            "param_dist": {
                "clf__n_estimators": [150, 250],
                "clf__max_depth": [3, 5] if is_tiny else [4, 6, 8],
                "clf__min_samples_leaf": [3, 5] if is_tiny else [2, 4],
            },
            "search": "random",
        },
        {
            "label": "opt_logreg_l2_domain",
            "model_name": "logistic_regression_opt",
            "estimator": _pipe(LogisticRegression(max_iter=3000, random_state=seed), use_interact=True),
            "param_dist": {"clf__C": [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0], "clf__class_weight": [None, "balanced"]},
            "search": "grid",
        },
        {
            "label": "opt_logreg_elasticnet_mi",
            "model_name": "logistic_regression_mi",
            "estimator": _pipe(LogisticRegression(l1_ratio=1, solver="liblinear", max_iter=3000, random_state=seed), use_interact=True, selector="mi_k", k_mi=min(24, n_feats)),
            "param_dist": {"clf__C": [0.05, 0.15, 0.35, 0.75, 1.5, 3.0], "clf__class_weight": [None, "balanced"]},
            "search": "grid",
        },
        {
            "label": "opt_extratrees_domain",
            "model_name": "extra_trees_opt",
            "estimator": _pipe(ExtraTreesClassifier(random_state=seed, n_jobs=1), use_interact=True),
            "param_dist": {
                "clf__n_estimators": [200, 350],
                "clf__max_depth": [3, 5] if is_tiny else [4, 6, 8, 12, None],
                "clf__min_samples_leaf": [3, 5, 8] if is_tiny else [2, 4, 6],
                "clf__max_features": ["sqrt", 0.5, 0.7],
                "clf__class_weight": [None, "balanced"],
            },
            "search": "random",
        },
        {
            "label": "opt_random_forest_domain",
            "model_name": "random_forest_opt",
            "estimator": _pipe(RandomForestClassifier(random_state=seed, n_jobs=1), use_interact=True),
            "param_dist": {
                "clf__n_estimators": [200, 350],
                "clf__max_depth": [3, 4, 5] if is_tiny else [4, 6, 8, 12],
                "clf__min_samples_leaf": [3, 5, 8] if is_tiny else [2, 4, 6],
                "clf__max_features": ["sqrt", 0.5, 0.75],
            },
            "search": "random",
        },
        {
            "label": "opt_svm_rbf_robust",
            "model_name": "svm_rbf_opt",
            "estimator": _pipe(SVC(kernel="rbf", probability=True, random_state=seed), use_interact=True, selector="robust_scale"),
            "param_dist": {
                "clf__C": [0.1, 0.3, 0.7, 1.5, 3.0, 6.0],
                "clf__gamma": ["scale", "auto", 0.01, 0.03, 0.08],
                "clf__class_weight": [None, "balanced"],
            },
            "search": "random",
        },
        {
            "label": "opt_gradient_boosting_domain",
            "model_name": "gradient_boosting_opt",
            "estimator": _pipe(GradientBoostingClassifier(random_state=seed), use_interact=True),
            "param_dist": {
                "clf__n_estimators": [60, 100, 150] if is_tiny else [80, 140, 220],
                "clf__learning_rate": [0.02, 0.04, 0.08],
                "clf__max_depth": [1, 2] if is_tiny else [2, 3],
                "clf__subsample": [0.75, 0.85, 1.0],
                "clf__min_samples_leaf": [4, 8] if is_tiny else [3, 6, 10],
            },
            "search": "random",
        },
    ]

    if HAS_XGB and not is_tiny:
        candidates.append(
            {
                "label": "opt_xgboost_regularized",
                "model_name": "xgboost_opt",
                "estimator": _pipe(XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=2, verbosity=0), use_interact=True),
                "param_dist": {
                    "clf__n_estimators": [80, 140, 220],
                    "clf__max_depth": [2, 3, 4],
                    "clf__learning_rate": [0.02, 0.04, 0.08],
                    "clf__subsample": [0.75, 0.9],
                    "clf__colsample_bytree": [0.65, 0.85],
                    "clf__reg_lambda": [2.0, 5.0, 15.0],
                    "clf__min_child_weight": [2, 5, 10],
                    "clf__scale_pos_weight": [1.0, spw],
                },
                "search": "random",
            }
        )

    if HAS_LGBM and not is_tiny:
        from lightgbm import LGBMClassifier

        candidates.append(
            {
                "label": "opt_lightgbm_regularized",
                "model_name": "lightgbm_opt",
                "estimator": _pipe(LGBMClassifier(random_state=seed, n_jobs=2, verbose=-1), use_interact=True),
                "param_dist": {
                    "clf__n_estimators": [100, 180],
                    "clf__num_leaves": [7, 15],
                    "clf__max_depth": [3, 5],
                    "clf__learning_rate": [0.03, 0.06],
                    "clf__min_child_samples": [8, 15],
                    "clf__reg_lambda": [1.0, 5.0],
                },
                "search": "optuna",
            }
        )

    if HAS_CATBOOST and not is_tiny:
        from catboost import CatBoostClassifier  # type: ignore

        candidates.append(
            {
                "label": "opt_catboost_regularized",
                "model_name": "catboost_opt",
                "estimator": _pipe(CatBoostClassifier(random_seed=seed, thread_count=2, verbose=0), use_interact=True),
                "param_dist": {
                    "clf__iterations": [150, 260],
                    "clf__depth": [3, 4, 5],
                    "clf__learning_rate": [0.02, 0.05],
                    "clf__l2_leaf_reg": [3.0, 8.0, 15.0],
                },
                "search": "optuna",
            }
        )

    if not is_tiny:
        candidates.append(
            {
                "label": "opt_mlp_robust",
                "model_name": "mlp_opt",
                "estimator": _pipe(
                    MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, validation_fraction=0.15, max_iter=350, random_state=seed),
                    use_interact=True,
                    selector="robust_scale",
                ),
                "param_dist": {
                    "clf__alpha": [0.05, 0.25, 1.0],
                    "clf__learning_rate_init": [0.001, 0.003],
                },
                "search": "grid",
            }
        )

    return candidates


def _ptbxl_candidates(feat_names: list[str], pos_ratio: float, seed: int, mode: str = "full") -> list[dict[str, Any]]:
    """Large patient-disjoint ECG candidates (XGBoost, LightGBM, CatBoost, HistGB, MLP, LogReg)."""
    spw = round((1.0 - pos_ratio) / max(pos_ratio, 1e-3), 3)
    cands: list[dict[str, Any]] = [
        {
            "label": "ptbxl_logreg_l2",
            "model_name": "logistic_regression",
            "estimator": LogisticRegression(max_iter=2000, random_state=seed),
            "param_dist": {"C": [0.25, 1.0]},
            "search": "grid",
        },
        {
            "label": "ptbxl_histgb_tuned",
            "model_name": "hist_gradient_boosting",
            "estimator": HistGradientBoostingClassifier(random_state=seed, early_stopping=True, n_iter_no_change=12),
            "param_dist": {
                "max_iter": [240, 340],
                "learning_rate": [0.04, 0.06],
                "max_depth": [6, 8],
                "min_samples_leaf": [25, 40],
                "l2_regularization": [1.0, 4.0],
            },
            "search": "optuna",
        },
        {
            "label": "ptbxl_mlp_scaled",
            "model_name": "mlp_ecg",
            "estimator": Pipeline(
                [
                    ("scale", RobustScaler()),
                    ("clf", MLPClassifier(hidden_layer_sizes=(64,), batch_size=256, early_stopping=True, validation_fraction=0.1, max_iter=35, random_state=seed)),
                ]
            ),
            "param_dist": {"clf__alpha": [0.25, 1.0]},
            "search": "grid",
        },
    ]
    if mode == "full":
        cands.append(
            {
                "label": "ptbxl_extratrees_tuned",
                "model_name": "extra_trees",
                "estimator": ExtraTreesClassifier(random_state=seed, n_jobs=2),
                "param_dist": {
                    "n_estimators": [120],
                    "max_depth": [12, 16],
                    "min_samples_leaf": [4, 8],
                    "max_features": ["sqrt"],
                },
                "search": "random",
            }
        )
    if HAS_XGB:
        cands.append(
            {
                "label": "ptbxl_xgboost_deep_reg",
                "model_name": "xgboost",
                "estimator": XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=4, verbosity=0),
                "param_dist": {
                    "n_estimators": [350, 500],
                    "max_depth": [5, 6],
                    "learning_rate": [0.03, 0.05],
                    "subsample": [0.8],
                    "colsample_bytree": [0.55, 0.75],
                    "reg_lambda": [3.0, 10.0],
                    "min_child_weight": [5, 10],
                    "scale_pos_weight": [1.0, spw],
                },
                "search": "optuna",
            }
        )
    if HAS_LGBM:
        from lightgbm import LGBMClassifier

        cands.append(
            {
                "label": "ptbxl_lightgbm_tuned",
                "model_name": "lightgbm",
                "estimator": LGBMClassifier(random_state=seed, n_jobs=4, verbose=-1),
                "param_dist": {
                    "n_estimators": [350, 550],
                    "num_leaves": [24, 48, 64],
                    "max_depth": [6, 8],
                    "learning_rate": [0.03, 0.05],
                    "subsample": [0.8],
                    "colsample_bytree": [0.65, 0.85],
                    "reg_lambda": [2.0, 8.0],
                },
                "search": "optuna",
            }
        )
    if HAS_CATBOOST:
        from catboost import CatBoostClassifier  # type: ignore

        cands.append(
            {
                "label": "ptbxl_catboost_tuned",
                "model_name": "catboost",
                "estimator": CatBoostClassifier(random_seed=seed, thread_count=4, verbose=0),
                "param_dist": {
                    "iterations": [450, 650],
                    "depth": [5, 6, 7],
                    "learning_rate": [0.04, 0.07],
                    "l2_leaf_reg": [3.0, 10.0],
                },
                "search": "optuna",
            }
        )
    return cands


def _tune_with_optuna_or_random(
    estimator: Any,
    param_dist: dict[str, list[Any]],
    search_kind: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    n_iter: int,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    """Use Optuna TPE Bayesian search when enabled and installed, else deterministic RandomizedSearchCV."""
    total_combos = int(np.prod([len(v) for v in param_dist.values()]))
    if HAS_OPTUNA and search_kind == "optuna" and total_combos > 3:
        import optuna  # type: ignore

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        n_trials = min(max(n_iter, 6), total_combos)
        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)

        def _obj(trial: Any) -> float:
            params = {k: trial.suggest_categorical(k, vals) for k, vals in param_dist.items()}
            aucs: list[float] = []
            for tr_i, va_i in inner_splits:
                est = clone(estimator).set_params(**params)
                est.fit(X_tr[tr_i], y_tr[tr_i])
                p = est.predict_proba(X_tr[va_i])[:, 1]
                if len(np.unique(y_tr[va_i])) == 2:
                    aucs.append(float(roc_auc_score(y_tr[va_i], p)))
            return float(np.mean(aucs)) if aucs else 0.5

        study.optimize(_obj, n_trials=n_trials, show_progress_bar=False)
        best_params = dict(study.best_params)
        best_est = clone(estimator).set_params(**best_params)
        best_est.fit(X_tr, y_tr)
        return best_est, best_params

    effective_iter = min(n_iter, total_combos) if search_kind in {"random", "optuna"} else min(12, total_combos)
    rs = RandomizedSearchCV(
        estimator,
        param_distributions=param_dist,
        n_iter=effective_iter,
        scoring="roc_auc",
        cv=inner_splits,
        random_state=seed,
        n_jobs=1,
    )
    rs.fit(X_tr, y_tr)
    return rs.best_estimator_, dict(rs.best_params_)


def _optimize_single_task(
    task_id: str,
    opt_cfg: dict[str, Any],
    p4_cfg: dict[str, Any],
    mode: str,
    tracker: LocalExperimentTracker,
    root: Path,
) -> dict[str, Any]:
    """Optimize one supported task strictly on train CV + val, then evaluate untouched test ONCE."""
    spec = get_task_spec(task_id)
    data = load_task_artifacts(spec, p4_cfg, root)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    feat_names = data["feature_names"]
    seed = int(opt_cfg["random_seed"])
    mode_cfg = opt_cfg["modes"][mode]
    n_iter = int(mode_cfg["n_random_iter"])
    min_sens = float(opt_cfg["min_sensitivity_by_task"].get(task_id, 0.78))

    cv_splits = _build_cv_splits(y_tr, task_id, data["train_groups"], mode_cfg, seed)
    pos_ratio = float(np.mean(y_tr))
    is_ptbxl = task_id == "ecg_abnormality_ptbxl"
    blueprints = _ptbxl_candidates(feat_names, pos_ratio, seed, mode=mode) if is_ptbxl else _tabular_candidate_blueprints(
        task_id, feat_names, len(y_tr), pos_ratio, seed, n_iter
    )

    cand_records: list[dict[str, Any]] = []
    fitted_by_label: dict[str, tuple[Any, np.ndarray, float, float, float]] = {}

    for bp in blueprints:
        label = bp["label"]
        t0 = time.perf_counter()
        print(f"  -> [{task_id}] tuning {label}...", flush=True)
        # Nested/repeated CV parameter tuning strictly inside X_train
        inner_cv = StratifiedGroupKFold(n_splits=3) if (is_ptbxl and data["train_groups"] is not None) else StratifiedKFold(n_splits=min(3, len(cv_splits)), shuffle=True, random_state=seed)
        inner_splits = (
            list(inner_cv.split(X_tr, y_tr, groups=data["train_groups"]))[:2]
            if (is_ptbxl and data["train_groups"] is not None)
            else list(inner_cv.split(X_tr, y_tr))
        )

        best_est, best_params = _tune_with_optuna_or_random(
            bp["estimator"],
            bp["param_dist"],
            bp["search"],
            X_tr,
            y_tr,
            inner_splits,
            n_iter=min(n_iter, 2 if (is_ptbxl and mode == "quick") else (3 if is_ptbxl else n_iter)),
            seed=seed,
        )

        # Full repeated/grouped CV mean ± std on X_train with winning config
        cv_auc_mean, cv_auc_std, cv_bal_mean, cv_bal_std = _evaluate_cv_stability(best_est, X_tr, y_tr, cv_splits)
        best_est.fit(X_tr, y_tr)
        dur = round(time.perf_counter() - t0, 3)

        val_probs = best_est.predict_proba(X_va)[:, 1]
        val_m = compute_binary_metrics(y_va, (val_probs >= 0.50).astype(int), val_probs)
        val_auc = float(val_m["roc_auc"] or 0.5)
        val_bal = float(val_m["balanced_accuracy"] or 0.5)
        # Anti-overfit generalization score strictly on CV + validation (NEVER test!)
        sel_score = round(0.45 * cv_auc_mean + 0.45 * val_auc + 0.10 * val_bal - 0.35 * cv_auc_std, 6)

        rec = {
            "task_id": task_id,
            "candidate_label": label,
            "model_name": bp["model_name"],
            "hyperparameters": {k: str(v) if not isinstance(v, (int, float, bool, str, type(None))) else v for k, v in best_params.items()},
            "cv_roc_auc_mean": cv_auc_mean,
            "cv_roc_auc_std": cv_auc_std,
            "cv_bal_acc_mean": cv_bal_mean,
            "cv_bal_acc_std": cv_bal_std,
            "validation_metrics": val_m,
            "selection_score": sel_score,
            "train_duration_sec": dur,
        }
        cand_records.append(rec)
        fitted_by_label[label] = (best_est, val_probs, sel_score, cv_auc_mean, cv_auc_std)
        print(f"     done ({dur}s) | CV AUC={cv_auc_mean:.4f}±{cv_auc_std:.4f} | Val AUC={val_auc:.4f} Acc={val_m['accuracy']:.4f}", flush=True)

    # Ensembles (Soft Voting + Stacking) built strictly from top-3 diverse single models on CV/Val
    sorted_singles = sorted(cand_records, key=lambda r: r["selection_score"], reverse=True)
    top3_ests = [(r["candidate_label"], fitted_by_label[r["candidate_label"]][0]) for r in sorted_singles[:3]]
    ens_cv = StratifiedGroupKFold(n_splits=3) if (is_ptbxl and data["train_groups"] is not None) else StratifiedKFold(n_splits=5 if len(y_tr) >= 100 else 3, shuffle=True, random_state=seed)
    ens_cv_param = list(ens_cv.split(X_tr, y_tr, groups=data["train_groups"])) if (is_ptbxl and data["train_groups"] is not None) else ens_cv

    # Also include existing previous baseline in validation race (if feature dimensions match) so CV+Val never regresses!
    task_root = root / "saved_models" / task_id
    bak_dir = task_root / "previous_phase4_baseline"
    sel_dir = task_root / "selected_model"
    ref_dir = bak_dir if bak_dir.is_dir() else sel_dir
    if ref_dir.is_dir() and (ref_dir / "model_bundle.joblib").is_file():
        try:
            ref_bundle = load_trained_artifact(ref_dir)
            if len(ref_bundle.transformed_feature_names) == X_tr.shape[1]:
                from sklearn.base import clone
                ref_est = clone(ref_bundle.estimator)
                cv_auc_m, cv_auc_s, cv_bal_m, cv_bal_s = _evaluate_cv_stability(ref_est, X_tr, y_tr, cv_splits)
                ref_est.fit(X_tr, y_tr)
                ref_vp = ref_est.predict_proba(X_va)[:, 1]
                ref_vm = compute_binary_metrics(y_va, (ref_vp >= 0.50).astype(int), ref_vp)
                ref_vauc = float(ref_vm["roc_auc"] or 0.5)
                ref_vbal = float(ref_vm["balanced_accuracy"] or 0.5)
                ref_sel = round(0.45 * cv_auc_m + 0.45 * ref_vauc + 0.10 * ref_vbal - 0.35 * cv_auc_s, 6)
                cand_records.append(
                    {
                        "task_id": task_id,
                        "candidate_label": f"baseline_{ref_bundle.model_name}",
                        "model_name": ref_bundle.model_name,
                        "hyperparameters": ref_bundle.hyperparameters,
                        "cv_roc_auc_mean": cv_auc_m,
                        "cv_roc_auc_std": cv_auc_s,
                        "cv_bal_acc_mean": cv_bal_m,
                        "cv_bal_acc_std": cv_bal_s,
                        "validation_metrics": ref_vm,
                        "selection_score": ref_sel,
                        "train_duration_sec": 0.0,
                    }
                )
                fitted_by_label[f"baseline_{ref_bundle.model_name}"] = (ref_est, ref_vp, ref_sel, cv_auc_m, cv_auc_s)
        except Exception:
            pass

    ens_blueprints: list[tuple[str, str, Any]] = []
    if is_ptbxl:
        # Select top-3 diverse single PTB-XL models and tune voting weights strictly on validation
        top3_labels = [r["candidate_label"] for r in sorted_singles[:3]]
        top3_val_mat = np.column_stack([fitted_by_label[lbl][1] for lbl in top3_labels])
        best_w = (1, 1, 1)
        best_w_auc = -1.0
        for cand_w in ((1, 1, 1), (2, 1, 1), (3, 2, 1), (2, 2, 1)):
            w_arr = np.asarray(cand_w, dtype=float)
            vp = np.average(top3_val_mat, axis=1, weights=w_arr)
            v_auc = float(roc_auc_score(y_va, vp))
            if v_auc > best_w_auc:
                best_w_auc = v_auc
                best_w = cand_w
        ens_blueprints.append(
            (
                "opt_ptbxl_weighted_voting_top3",
                "weighted_voting_ensemble",
                VotingClassifier(estimators=top3_ests, voting="soft", weights=list(best_w)),
            )
        )
    else:
        ens_blueprints.append(
            ("opt_soft_voting_top3", "soft_voting_ensemble", VotingClassifier(estimators=top3_ests, voting="soft"))
        )
        # Complex stacking / calibrated ensembles reserved for >=300 training samples to prevent small-cohort overfitting
        if len(y_tr) >= 300:
            ens_blueprints.extend(
                [
                    (
                        "opt_stacking_top3",
                        "stacking_ensemble",
                        StackingClassifier(
                            estimators=top3_ests,
                            final_estimator=LogisticRegression(C=0.5, random_state=seed),
                            cv=ens_cv_param,
                            n_jobs=1,
                        ),
                    ),
                    (
                        "opt_calibrated_voting_top3",
                        "calibrated_voting_ensemble",
                        CalibratedClassifierCV(
                            estimator=VotingClassifier(estimators=top3_ests, voting="soft"),
                            method="sigmoid",
                            cv=3,
                        ),
                    ),
                ]
            )

    for e_label, e_mname, e_est in ens_blueprints:
        t0 = time.perf_counter()
        print(f"  -> [{task_id}] evaluating {e_label}...", flush=True)
        ens_cv_eval = cv_splits[:5] if len(cv_splits) > 5 else cv_splits
        cv_auc_mean, cv_auc_std, cv_bal_mean, cv_bal_std = _evaluate_cv_stability(e_est, X_tr, y_tr, ens_cv_eval)
        e_est.fit(X_tr, y_tr)
        dur = round(time.perf_counter() - t0, 3)

        val_probs = e_est.predict_proba(X_va)[:, 1]
        val_m = compute_binary_metrics(y_va, (val_probs >= 0.50).astype(int), val_probs)
        val_auc = float(val_m["roc_auc"] or 0.5)
        val_bal = float(val_m["balanced_accuracy"] or 0.5)
        sel_score = round(0.45 * cv_auc_mean + 0.45 * val_auc + 0.10 * val_bal - 0.35 * cv_auc_std, 6)
        cand_records.append(
            {
                "task_id": task_id,
                "candidate_label": e_label,
                "model_name": e_mname,
                "hyperparameters": {"members": [m[0] for m in top3_ests]},
                "cv_roc_auc_mean": cv_auc_mean,
                "cv_roc_auc_std": cv_auc_std,
                "cv_bal_acc_mean": cv_bal_mean,
                "cv_bal_acc_std": cv_bal_std,
                "validation_metrics": val_m,
                "selection_score": sel_score,
                "train_duration_sec": dur,
            }
        )
        fitted_by_label[e_label] = (e_est, val_probs, sel_score, cv_auc_mean, cv_auc_std)
        print(f"     done ({dur}s) | CV AUC={cv_auc_mean:.4f}±{cv_auc_std:.4f} | Val AUC={val_auc:.4f} Acc={val_m['accuracy']:.4f}", flush=True)

    winner_rec = max(cand_records, key=lambda r: r["selection_score"])
    win_label = winner_rec["candidate_label"]
    win_est, win_val_probs, _, win_cv_auc, win_cv_std = fitted_by_label[win_label]

    # Select threshold strictly on validation predictions with task-specific sensitivity floor
    thr_report = select_validation_threshold(y_va, win_val_probs, min_sensitivity=min_sens, score_kind="probability")
    frozen_thr = float(thr_report["selected_threshold"])

    # Freeze champion & evaluate UNTOUCHED test split ONCE
    test_probs = win_est.predict_proba(X_te)[:, 1]
    test_preds_sel = (test_probs >= frozen_thr).astype(int)
    test_preds_def = (test_probs >= 0.50).astype(int)
    test_metrics_sel = compute_binary_metrics(y_te, test_preds_sel, test_probs)
    test_metrics_def = compute_binary_metrics(y_te, test_preds_def, test_probs)
    test_cis = bootstrap_binary_confidence_intervals(
        y_te,
        test_preds_sel,
        test_probs,
        group_ids=data["test_groups"],
        n_resamples=int(mode_cfg["bootstrap_resamples"]),
        confidence_level=0.95,
        random_state=seed,
    )

    # External validation evaluation (ZERO target-label tuning; also report unsupervised Saerens EM)
    external_eval = None
    if data["external_data"] is not None:
        X_ext, y_ext = data["external_data"]
        ext_probs = win_est.predict_proba(X_ext)[:, 1]
        ext_preds_frozen = (ext_probs >= frozen_thr).astype(int)
        ext_probs_saerens, pi_est = saerens_em_prior_adapt(ext_probs, source_prior_pos=pos_ratio)
        ext_preds_saerens = (ext_probs_saerens >= frozen_thr).astype(int)
        external_eval = {
            "cohort": "z_alizadeh_sani_tehran_harmonized",
            "n_records": int(len(y_ext)),
            "metrics_at_frozen_threshold": compute_binary_metrics(y_ext, ext_preds_frozen, ext_probs),
            "unsupervised_saerens_em_adaptation": {
                "estimated_target_prevalence_zero_labels": pi_est,
                "metrics_at_frozen_threshold": compute_binary_metrics(y_ext, ext_preds_saerens, ext_probs_saerens),
            },
        }

    # Also configure Clean ExtraTrees / RF n_jobs=1 to avoid loky subprocess overhead on Windows
    # Backup previous baseline model before updating selected_model/
    task_root = root / "saved_models" / task_id
    sel_dir = task_root / "selected_model"
    bak_dir = task_root / "previous_phase4_baseline"
    if sel_dir.is_dir() and not bak_dir.is_dir():
        shutil.copytree(sel_dir, bak_dir)

    version = f"opt-v3-{data['fingerprint'][:8]}"
    bundle = ShiftGuardModelBundle(
        task_id=task_id,
        model_name=winner_rec["model_name"],
        model_version=version,
        preprocessor=data["preprocessor"],
        estimator=win_est,
        raw_input_columns=data["raw_input_columns"],
        transformed_feature_names=feat_names,
        label_mapping=data["label_mapping"],
        selected_threshold=frozen_thr,
        score_kind="probability",
        dataset_fingerprint=data["fingerprint"],
        hyperparameters=winner_rec["hyperparameters"],
        random_seed=seed,
        selection_status="selected",
    )
    meta_extra = {
        "mode": f"optimized_{mode}",
        "candidate_label": win_label,
        "cv_roc_auc_mean": win_cv_auc,
        "cv_roc_auc_std": win_cv_std,
        "validation_metrics": winner_rec["validation_metrics"],
        "threshold_selection": thr_report,
        "test_metrics_at_selected_threshold": test_metrics_sel,
        "test_metrics_at_default_threshold": test_metrics_def,
        "test_bootstrap_ci": test_cis,
        "external_validation": external_eval,
        "train_duration_sec": winner_rec["train_duration_sec"],
        "split_counts": data["split_metadata"].get("counts", {}),
    }
    save_trained_artifact(sel_dir, bundle, meta_extra)

    if is_ptbxl:
        # Always save validation/test probabilities instantly; compute 3-fold OOF in full mode
        if mode == "full":
            oof_p = np.zeros(len(y_tr), dtype=np.float64)
            for tr_i, va_i in cv_splits:
                fold_est = clone(win_est)
                fold_est.fit(X_tr[tr_i], y_tr[tr_i])
                oof_p[va_i] = fold_est.predict_proba(X_tr[va_i])[:, 1]
            np.save(sel_dir / "oof_probs.npy", oof_p)
        np.save(sel_dir / "val_probs.npy", win_val_probs)
        np.save(sel_dir / "test_probs.npy", test_probs)

    # Save diagnostic plots
    plots_dir = root / opt_cfg["paths"]["plots_dir"]
    p4_plots_dir = root / p4_cfg["paths"]["plots_dir"]
    diag_plot = plot_roc_pr_calibration_threshold(
        task_id,
        winner_rec["model_name"],
        y_va,
        win_val_probs,
        y_te,
        test_probs,
        frozen_thr,
        plots_dir / f"{task_id}_diagnostics.png",
    )
    val_score_map = {lbl: tup[1] for lbl, tup in fitted_by_label.items()}
    roc_p = plot_roc_and_pr_curves(
        task_id,
        y_va,
        val_score_map,
        winner_rec["model_name"],
        y_te,
        test_probs,
        p4_plots_dir / f"{task_id}_roc_pr.png",
    )
    cm_p = plot_confusion_matrix_heatmap(task_id, winner_rec["model_name"], test_metrics_sel["confusion_matrix"], p4_plots_dir / f"{task_id}_confusion_matrix.png")

    # Log all candidate experiments cleanly
    def _rel_str(p_like: str | Path | None) -> str | None:
        if p_like is None:
            return None
        try:
            return Path(p_like).resolve().relative_to(root.resolve()).as_posix()
        except Exception:
            return str(p_like)

    for rec in cand_records:
        is_win = rec["candidate_label"] == win_label
        tracker.record(
            {
                "experiment_id": f"OPT-{uuid.uuid4().hex[:8].upper()}",
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "task_id": task_id,
                "dataset_fingerprint": data["fingerprint"],
                "mode": mode,
                "model_name": f"{rec['candidate_label']} ({rec['model_name']})",
                "status": "completed",
                "selection_status": "selected" if is_win else "candidate",
                "train_duration_sec": rec["train_duration_sec"],
                "cv_roc_auc_mean": rec["cv_roc_auc_mean"],
                "cv_roc_auc_std": rec["cv_roc_auc_std"],
                "validation_metrics": rec["validation_metrics"],
                "test_metrics": test_metrics_sel if is_win else None,
                "selected_threshold": frozen_thr if is_win else None,
                "hyperparameters": rec["hyperparameters"],
                "artifact_dir": _rel_str(sel_dir) if is_win else None,
            }
        )

    # Update Phase 4 per-task summary JSON so existing Phase 4 tests & API endpoints reflect optimized champion
    p4_task_summary = {
        "task_id": task_id,
        "task_name": spec.task_name,
        "dataset_source": spec.dataset_source,
        "mode": f"optimized_{mode}",
        "dataset_fingerprint": data["fingerprint"],
        "selected_model": winner_rec["model_name"],
        "selected_candidate_label": win_label,
        "selected_model_version": version,
        "selected_artifact_dir": _rel_str(sel_dir),
        "selected_artifact_file": _rel_str(sel_dir / "model_bundle.joblib"),
        "threshold_selection": thr_report,
        "test_metrics_at_selected_threshold": test_metrics_sel,
        "test_metrics_at_default_threshold": test_metrics_def,
        "test_bootstrap_95ci": test_cis,
        "external_validation": external_eval,
        "candidates": [
            {
                "experiment_id": f"OPT-{i:02d}",
                "model_name": r["candidate_label"],
                "selection_status": "selected" if r["candidate_label"] == win_label else "candidate",
                "cv_roc_auc_mean": r["cv_roc_auc_mean"],
                "validation_metrics": r["validation_metrics"],
                "train_duration_sec": r["train_duration_sec"],
                "best_hyperparameters": r["hyperparameters"],
            }
            for i, r in enumerate(cand_records, 1)
        ],
        "plots": {"diagnostics": _rel_str(diag_plot), "roc_pr": _rel_str(roc_p), "confusion_matrix": _rel_str(cm_p)},
    }
    p4_task_path = root / p4_cfg["paths"]["reports_dir"] / f"{task_id}_summary.json"
    p4_task_path.write_text(json.dumps(p4_task_summary, indent=2), encoding="utf-8")
    sync_phase4_master_reports(root, mode=f"optimized_{mode}")
    return p4_task_summary


def sync_phase4_master_reports(root: Path, mode: str = "optimized_full") -> None:
    """Keep phase4_summary.json and experiments.json synchronized across every per-task summary on disk."""
    p4_cfg = load_phase4_config(root / "configs" / "phase4_training.json")
    rep_dir = root / p4_cfg["paths"]["reports_dir"]
    p4_master_p = rep_dir / "phase4_summary.json"
    p4_master = (
        json.loads(p4_master_p.read_text(encoding="utf-8"))
        if p4_master_p.is_file()
        else {"mode": mode, "supported_tasks": {}, "blocked_or_deferred_tasks": {}}
    )
    p4_master["mode"] = mode
    for tid in list_supported_task_ids(include_exploratory=True):
        tp = rep_dir / f"{tid}_summary.json"
        if tp.is_file():
            p4_master["supported_tasks"][tid] = json.loads(tp.read_text(encoding="utf-8"))
    p4_master_p.write_text(json.dumps(p4_master, indent=2), encoding="utf-8")

    synced_exps = []
    for tid, tdata in p4_master["supported_tasks"].items():
        for c in tdata.get("candidates", []):
            synced_exps.append(
                {
                    "experiment_id": c.get("experiment_id"),
                    "task_id": tid,
                    "model_name": c.get("model_name"),
                    "selection_status": c.get("selection_status"),
                    "cv_roc_auc_mean": c.get("cv_roc_auc_mean"),
                    "validation_metrics": c.get("validation_metrics"),
                    "test_metrics": tdata.get("test_metrics_at_selected_threshold") if c.get("selection_status") == "selected" else None,
                    "train_duration_sec": c.get("train_duration_sec"),
                }
            )
    (root / p4_cfg["paths"]["experiments_json"]).write_text(json.dumps(synced_exps, indent=2), encoding="utf-8")


def run_complete_optimization(
    mode: str = "full",
    tasks_filter: list[str] | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Phases 1-11 ML optimization, refresh Phase 4/5/6 artifacts, and produce before/after tables."""
    root = root_dir or PROJECT_ROOT
    opt_cfg = load_optimization_config(root / "configs" / "phase_optimization.json")
    p4_cfg = load_phase4_config(root / "configs" / "phase4_training.json")

    baseline_snap = capture_baseline_snapshot(root / opt_cfg["paths"]["baseline_snapshot"], root_dir=root)
    tracker = LocalExperimentTracker(
        root / opt_cfg["paths"]["experiments_csv"],
        root / opt_cfg["paths"]["experiments_json"],
    )

    p4_master_p = root / p4_cfg["paths"]["reports_dir"] / "phase4_summary.json"
    p4_master = (
        json.loads(p4_master_p.read_text(encoding="utf-8"))
        if p4_master_p.is_file()
        else {"mode": f"optimized_{mode}", "supported_tasks": {}, "blocked_or_deferred_tasks": {}}
    )
    p4_master["mode"] = f"optimized_{mode}"

    selected_tasks = [
        tid for tid in list_supported_task_ids(include_exploratory=True)
        if not tasks_filter or tid in tasks_filter
    ]

    for tid in list_supported_task_ids(include_exploratory=True):
        if tid in selected_tasks:
            print(f"=== Optimizing Task: {tid} (mode={mode}) ===", flush=True)
            p4_master["supported_tasks"][tid] = _optimize_single_task(tid, opt_cfg, p4_cfg, mode, tracker, root)
        else:
            existing_task_p = root / p4_cfg["paths"]["reports_dir"] / f"{tid}_summary.json"
            if existing_task_p.is_file():
                p4_master["supported_tasks"][tid] = json.loads(existing_task_p.read_text(encoding="utf-8"))

    p4_master_p.write_text(json.dumps(p4_master, indent=2), encoding="utf-8")
    generate_phase4_markdown_report(p4_master_p, root / p4_cfg["paths"]["reports_dir"] / "phase4_comparison_report.md")

    # Sync reports/phase4/experiments.json so API ModelPerformancePage reads updated candidates cleanly
    p4_exp_p = root / p4_cfg["paths"]["experiments_json"]
    synced_exps = []
    for tid, tdata in p4_master["supported_tasks"].items():
        for c in tdata.get("candidates", []):
            synced_exps.append(
                {
                    "experiment_id": c.get("experiment_id"),
                    "task_id": tid,
                    "model_name": c.get("model_name"),
                    "selection_status": c.get("selection_status"),
                    "cv_roc_auc_mean": c.get("cv_roc_auc_mean"),
                    "validation_metrics": c.get("validation_metrics"),
                    "test_metrics": tdata["test_metrics_at_selected_threshold"] if c.get("selection_status") == "selected" else None,
                    "train_duration_sec": c.get("train_duration_sec"),
                }
            )
    p4_exp_p.write_text(json.dumps(synced_exps, indent=2), encoding="utf-8")

    # Build Before vs After comparison table strictly from frozen baseline_snapshot & new test metrics
    comparison_rows: list[dict[str, Any]] = []
    for tid in list_supported_task_ids(include_exploratory=True):
        old_t = (baseline_snap.get("tasks", {}).get(tid) or {}).get("test_metrics") or {}
        old_name = (baseline_snap.get("tasks", {}).get(tid) or {}).get("model_name") or "unknown"
        new_t_data = p4_master["supported_tasks"].get(tid) or {}
        new_t = new_t_data.get("test_metrics_at_selected_threshold") or {}
        old_acc = old_t.get("accuracy")
        new_acc = new_t.get("accuracy")
        diff_pp = round((float(new_acc) - float(old_acc)) * 100.0, 2) if (old_acc is not None and new_acc is not None) else None
        comparison_rows.append(
            {
                "task_id": tid,
                "previous_model": old_name,
                "previous_accuracy": old_acc,
                "previous_roc_auc": old_t.get("roc_auc"),
                "improved_model": new_t_data.get("selected_candidate_label") or new_t_data.get("selected_model"),
                "new_accuracy": new_acc,
                "new_balanced_accuracy": new_t.get("balanced_accuracy"),
                "new_sensitivity": new_t.get("recall_sensitivity"),
                "new_specificity": new_t.get("specificity"),
                "new_roc_auc": new_t.get("roc_auc"),
                "accuracy_delta_pp": diff_pp,
            }
        )

    comp_plot = plot_before_after_summary(
        comparison_rows, root / opt_cfg["paths"]["plots_dir"] / "before_after_accuracy.png"
    )
    comp_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "optional_packages": {"xgboost": HAS_XGB, "lightgbm": HAS_LGBM, "catboost": HAS_CATBOOST, "optuna": HAS_OPTUNA},
        "comparison_rows": comparison_rows,
        "comparison_plot": comp_plot,
    }
    comp_j = root / opt_cfg["paths"]["comparison_json"]
    comp_j.parent.mkdir(parents=True, exist_ok=True)
    comp_j.write_text(json.dumps(comp_payload, indent=2), encoding="utf-8")
    _write_comparison_markdown(comp_payload, root / opt_cfg["paths"]["comparison_md"])
    return comp_payload


def _write_comparison_markdown(comp: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# ShiftGuard — Model Optimization Before vs. After Comparison",
        "",
        f"- **Mode:** `{comp['mode']}` | **Optional Libraries:** `{json.dumps(comp['optional_packages'])}`",
        "",
        "| Task | Previous model | Previous accuracy | Improved model | New accuracy | Balanced accuracy | ROC-AUC | Improvement |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in comp["comparison_rows"]:
        prev_s = f"{r['previous_accuracy'] * 100:.2f}%" if r["previous_accuracy"] is not None else "N/A"
        new_s = f"{r['new_accuracy'] * 100:.2f}%" if r["new_accuracy"] is not None else "N/A"
        bal_s = f"{r['new_balanced_accuracy'] * 100:.2f}%" if r["new_balanced_accuracy"] is not None else "N/A"
        auc_s = f"{r['new_roc_auc']:.4f}" if r["new_roc_auc"] is not None else "N/A"
        imp_s = f"{r['accuracy_delta_pp']:+.2f} pp" if r["accuracy_delta_pp"] is not None else "N/A"
        lines.append(
            f"| `{r['task_id']}` | `{r['previous_model']}` | {prev_s} | `{r['improved_model']}` | {new_s} | {bal_s} | {auc_s} | {imp_s} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
