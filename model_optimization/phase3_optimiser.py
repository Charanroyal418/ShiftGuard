"""Phase 3 systematic ML model optimization, imbalance, feature selection, validation & safe promotion."""

from __future__ import annotations

import gc
import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest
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
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_processing.phase2_pipeline import TrainOnlyPercentileClipper
from explainability.pipeline import load_phase6_config, run_all_phase6_xai
from model_evaluation.metrics import (
    bootstrap_binary_confidence_intervals,
    compute_binary_metrics,
    select_validation_threshold,
)
from model_optimization.audit import capture_baseline_snapshot
from model_optimization.feature_transforms import ClinicalInteractionTransform, CollinearAndArtifactPruner
from model_optimization.forensics import investigate_cross_hospital_generalization
from model_optimization.optimizer import (
    HAS_CATBOOST,
    HAS_LGBM,
    HAS_XGB,
    _mi_score_func,
    load_optimization_config,
    sync_phase4_master_reports,
)
from model_optimization.saerens_adaptation import saerens_em_prior_adapt
from model_training.artifacts import ShiftGuardModelBundle, load_trained_artifact, save_trained_artifact
from model_training.task_registry import get_task_spec, list_supported_task_ids
from model_training.trainer import load_phase4_config, load_task_artifacts
from reliability_experiments.pipeline import run_all_phase5_reliability


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_cv(y_tr: np.ndarray, task_id: str, train_groups: np.ndarray | None, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    if task_id == "ecg_abnormality_ptbxl" and train_groups is not None:
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(y_tr)), y_tr, groups=train_groups))
    min_cls = int(min(np.sum(y_tr == 0), np.sum(y_tr == 1)))
    n_splits = max(3, min(5, min_cls))
    n_repeats = 3 if len(y_tr) < 350 else 1
    if n_repeats > 1:
        splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y_tr)), y_tr))


def _cv_metrics(est: Any, X_tr: np.ndarray, y_tr: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float, float, float]:
    aucs: list[float] = []
    bals: list[float] = []
    for tr_i, va_i in splits:
        m = clone(est)
        m.fit(X_tr[tr_i], y_tr[tr_i])
        probs = m.predict_proba(X_tr[va_i])[:, 1]
        preds = (probs >= 0.50).astype(int)
        if len(np.unique(y_tr[va_i])) == 2:
            aucs.append(float(roc_auc_score(y_tr[va_i], probs)))
        bals.append(float(balanced_accuracy_score(y_tr[va_i], preds)))
    return (
        round(float(np.mean(aucs)), 6) if aucs else 0.5,
        round(float(np.std(aucs)), 6) if aucs else 0.0,
        round(float(np.mean(bals)), 6) if bals else 0.5,
        round(float(np.std(bals)), 6) if bals else 0.0,
    )


def _select_bounded_threshold(y_val: np.ndarray, val_probs: np.ndarray, min_sens: float, is_tiny: bool) -> dict[str, Any]:
    """Use validation-only threshold selection while preventing extreme small-n thresholds on tiny cohorts."""
    if not is_tiny:
        return select_validation_threshold(y_val, val_probs, min_sensitivity=min_sens, score_kind="probability")

    best_thr = 0.50
    best_bal = -1.0
    for thr in np.linspace(0.30, 0.70, 41):
        m = compute_binary_metrics(y_val, (val_probs >= thr).astype(int), val_probs)
        sens = m["recall_sensitivity"] or 0.0
        bal = m["balanced_accuracy"] or 0.0
        if sens >= min_sens and bal > best_bal:
            best_bal = bal
            best_thr = float(thr)
    return {
        "selected_threshold": round(best_thr, 6),
        "default_threshold": 0.5,
        "selection_rationale": f"Bounded validation threshold [0.30, 0.70] for tiny cohort (n_val={len(y_val)}), min_sensitivity={min_sens}.",
        "validation_at_default": compute_binary_metrics(y_val, (val_probs >= 0.50).astype(int), val_probs),
        "validation_at_selected": compute_binary_metrics(y_val, (val_probs >= best_thr).astype(int), val_probs),
    }


def _build_phase3_candidates(
    task_id: str,
    feat_names: list[str],
    n_train: int,
    pos_ratio: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Build task-aware model, feature-selection, and training-only imbalance candidates."""
    spw = round((1.0 - pos_ratio) / max(pos_ratio, 1e-3), 3)
    drop_miss = task_id in {"heart_disease_harmonized_external", "heart_disease_multisite"}
    n_feats = len(feat_names)

    if task_id == "ecg_abnormality_ptbxl":
        cands: list[dict[str, Any]] = [
            {
                "label": "p3_ptbxl_logreg_pruned",
                "model_name": "logistic_regression_pruned",
                "estimator": Pipeline(
                    [
                        ("prune", CollinearAndArtifactPruner(feat_names, corr_threshold=0.94)),
                        ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
                    ]
                ),
                "param_dist": {"clf__C": [0.1, 0.5, 1.0], "clf__class_weight": [None, "balanced"]},
                "n_iter": 4,
            },
            {
                "label": "p3_ptbxl_histgb",
                "model_name": "hist_gradient_boosting",
                "estimator": HistGradientBoostingClassifier(random_state=seed, early_stopping=True, n_iter_no_change=12),
                "param_dist": {
                    "max_iter": [260, 380],
                    "learning_rate": [0.03, 0.05],
                    "max_depth": [6, 8],
                    "min_samples_leaf": [20, 35],
                    "l2_regularization": [1.0, 4.0],
                },
                "n_iter": 4,
            },
            {
                "label": "p3_ptbxl_mlp_pruned",
                "model_name": "mlp_ecg_pruned",
                "estimator": Pipeline(
                    [
                        ("prune", CollinearAndArtifactPruner(feat_names, corr_threshold=0.95)),
                        ("scale", RobustScaler()),
                        ("clf", MLPClassifier(hidden_layer_sizes=(96, 48), batch_size=256, early_stopping=True, validation_fraction=0.1, max_iter=40, random_state=seed)),
                    ]
                ),
                "param_dist": {"clf__alpha": [0.25, 1.0]},
                "n_iter": 2,
            },
        ]
        if HAS_XGB:
            from xgboost import XGBClassifier

            cands.append(
                {
                    "label": "p3_ptbxl_xgboost_reg",
                    "model_name": "xgboost",
                    "estimator": XGBClassifier(eval_metric="logloss", tree_method="hist", random_state=seed, n_jobs=2, verbosity=0),
                    "param_dist": {
                        "n_estimators": [400, 550],
                        "max_depth": [5, 6],
                        "learning_rate": [0.03, 0.04],
                        "subsample": [0.8],
                        "colsample_bytree": [0.6, 0.8],
                        "reg_lambda": [2.0, 6.0],
                        "min_child_weight": [8, 12],
                        "scale_pos_weight": [1.0, spw],
                    },
                    "n_iter": 4,
                }
            )
        if HAS_LGBM:
            from lightgbm import LGBMClassifier

            cands.append(
                {
                    "label": "p3_ptbxl_lightgbm",
                    "model_name": "lightgbm",
                    "estimator": LGBMClassifier(random_state=seed, n_jobs=2, verbose=-1),
                    "param_dist": {
                        "n_estimators": [400, 550],
                        "num_leaves": [31, 48],
                        "max_depth": [6, 8],
                        "learning_rate": [0.03, 0.05],
                        "subsample": [0.8],
                        "colsample_bytree": [0.65, 0.85],
                        "reg_lambda": [2.0, 6.0],
                    },
                    "n_iter": 4,
                }
            )
        if HAS_CATBOOST:
            from catboost import CatBoostClassifier  # type: ignore

            cands.append(
                {
                    "label": "p3_ptbxl_catboost",
                    "model_name": "catboost",
                    "estimator": CatBoostClassifier(random_seed=seed, thread_count=2, verbose=0),
                    "param_dist": {
                        "iterations": [450, 650],
                        "depth": [5, 6],
                        "learning_rate": [0.04, 0.06],
                        "l2_leaf_reg": [3.0, 8.0],
                    },
                    "n_iter": 3,
                }
            )
        return cands

    if task_id == "echo_post_mi_survival_baseline":
        return [
            {
                "label": "p3_echo_logreg_l2",
                "model_name": "logistic_regression",
                "estimator": Pipeline(
                    [
                        ("clip", TrainOnlyPercentileClipper(0.02, 0.98)),
                        ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
                    ]
                ),
                "param_dist": {"clf__C": [0.05, 0.1, 0.25, 0.5, 1.0], "clf__class_weight": [None, "balanced"]},
                "n_iter": 10,
            },
            {
                "label": "p3_echo_decision_tree_reg",
                "model_name": "decision_tree",
                "estimator": DecisionTreeClassifier(random_state=seed),
                "param_dist": {"max_depth": [2, 3], "min_samples_leaf": [5, 7, 9], "class_weight": [None, "balanced"]},
                "n_iter": 6,
            },
            {
                "label": "p3_echo_random_forest_shallow",
                "model_name": "random_forest",
                "estimator": RandomForestClassifier(random_state=seed, n_jobs=1),
                "param_dist": {"n_estimators": [100, 200], "max_depth": [2, 3, 4], "min_samples_leaf": [4, 6], "class_weight": [None, "balanced"]},
                "n_iter": 6,
            },
            {
                "label": "p3_echo_extratrees_shallow",
                "model_name": "extra_trees",
                "estimator": ExtraTreesClassifier(random_state=seed, n_jobs=1),
                "param_dist": {"n_estimators": [100, 200], "max_depth": [2, 3, 4], "min_samples_leaf": [4, 6], "class_weight": [None, "balanced"]},
                "n_iter": 6,
            },
        ]

    # Standard tabular cardiac tasks (cleveland, multisite, harmonized, z_alizadeh)
    def _tab_pipe(clf: Any, use_interact: bool = True, selector: str = "prune", use_smote: bool = False) -> Any:
        steps: list[tuple[str, Any]] = [
            ("interact", ClinicalInteractionTransform(task_id, feat_names, enabled=use_interact)),
            ("prune", CollinearAndArtifactPruner(feat_names, corr_threshold=0.94, drop_missing_indicators=drop_miss)),
            ("clip", TrainOnlyPercentileClipper(0.005, 0.995)),
        ]
        if selector == "robust":
            steps.append(("scale", RobustScaler()))
        elif selector == "mi":
            k_eff = min(22 if task_id == "z_alizadeh_sani_cad" else 18, max(5, n_feats - 1))
            steps.append(("select", SelectKBest(_mi_score_func, k=k_eff)))
        elif selector == "rfe":
            k_eff = min(16, max(5, n_feats // 2))
            steps.append(("select", RFE(LogisticRegression(C=0.5, max_iter=2000, random_state=seed), n_features_to_select=k_eff)))
        elif selector == "l1":
            steps.append(("select", SelectFromModel(LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.5, max_iter=2000, random_state=seed))))
        if use_smote:
            steps.append(("smote", SMOTE(random_state=seed, k_neighbors=3)))
            steps.append(("clf", clf))
            return ImbPipeline(steps)
        steps.append(("clf", clf))
        return Pipeline(steps)

    cands = [
        {
            "label": "p3_logreg_l2_pruned",
            "model_name": "logistic_regression",
            "estimator": _tab_pipe(LogisticRegression(max_iter=3000, random_state=seed), use_interact=True),
            "param_dist": {"clf__C": [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0], "clf__class_weight": [None, "balanced"]},
            "n_iter": 10,
        },
        {
            "label": "p3_logreg_l1_selected",
            "model_name": "logistic_regression_l1",
            "estimator": _tab_pipe(LogisticRegression(max_iter=3000, random_state=seed), use_interact=True, selector="l1"),
            "param_dist": {"clf__C": [0.05, 0.15, 0.35, 0.8, 1.5], "clf__class_weight": [None, "balanced"]},
            "n_iter": 8,
        },
        {
            "label": "p3_rf_mi_selected",
            "model_name": "random_forest",
            "estimator": _tab_pipe(RandomForestClassifier(random_state=seed, n_jobs=1), use_interact=True, selector="mi"),
            "param_dist": {"clf__n_estimators": [150, 250, 350], "clf__max_depth": [4, 6, 8, 10], "clf__min_samples_leaf": [2, 4, 6], "clf__class_weight": [None, "balanced"]},
            "n_iter": 8,
        },
        {
            "label": "p3_extratrees_balanced",
            "model_name": "extra_trees",
            "estimator": _tab_pipe(ExtraTreesClassifier(random_state=seed, n_jobs=1), use_interact=True),
            "param_dist": {"clf__n_estimators": [200, 350], "clf__max_depth": [4, 6, 8, 10], "clf__min_samples_leaf": [2, 4, 6], "clf__class_weight": [None, "balanced"]},
            "n_iter": 8,
        },
        {
            "label": "p3_svc_rbf_robust",
            "model_name": "svm_rbf",
            "estimator": _tab_pipe(SVC(kernel="rbf", probability=True, random_state=seed), use_interact=True, selector="robust"),
            "param_dist": {"clf__C": [0.1, 0.3, 0.8, 1.5, 3.0], "clf__gamma": ["scale", "auto", 0.02, 0.05], "clf__class_weight": [None, "balanced"]},
            "n_iter": 8,
        },
        {
            "label": "p3_gradient_boosting",
            "model_name": "gradient_boosting",
            "estimator": _tab_pipe(GradientBoostingClassifier(random_state=seed), use_interact=True),
            "param_dist": {"clf__n_estimators": [80, 140, 200], "clf__learning_rate": [0.02, 0.04, 0.07], "clf__max_depth": [2, 3], "clf__subsample": [0.75, 0.9], "clf__min_samples_leaf": [3, 6, 10]},
            "n_iter": 8,
        },
        {
            "label": "p3_rf_smote_cv",
            "model_name": "random_forest_smote",
            "estimator": _tab_pipe(RandomForestClassifier(random_state=seed, n_jobs=1), use_interact=False, selector="rfe", use_smote=True),
            "param_dist": {"clf__n_estimators": [150, 250], "clf__max_depth": [4, 6, 8], "clf__min_samples_leaf": [3, 5]},
            "n_iter": 5,
        },
    ]
    if HAS_XGB:
        from xgboost import XGBClassifier

        cands.append(
            {
                "label": "p3_xgboost_reg",
                "model_name": "xgboost",
                "estimator": _tab_pipe(XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=2, verbosity=0), use_interact=True),
                "param_dist": {
                    "clf__n_estimators": [100, 180],
                    "clf__max_depth": [2, 3, 4],
                    "clf__learning_rate": [0.02, 0.05],
                    "clf__subsample": [0.8],
                    "clf__reg_lambda": [2.0, 6.0, 12.0],
                    "clf__scale_pos_weight": [1.0, spw],
                },
                "n_iter": 6,
            }
        )
    if HAS_LGBM:
        from lightgbm import LGBMClassifier

        cands.append(
            {
                "label": "p3_lightgbm_reg",
                "model_name": "lightgbm",
                "estimator": _tab_pipe(LGBMClassifier(random_state=seed, n_jobs=2, verbose=-1), use_interact=True),
                "param_dist": {
                    "clf__n_estimators": [100, 180],
                    "clf__num_leaves": [7, 15],
                    "clf__max_depth": [3, 5],
                    "clf__learning_rate": [0.03, 0.06],
                    "clf__min_child_samples": [8, 15],
                },
                "n_iter": 5,
            }
        )
    if HAS_CATBOOST:
        from catboost import CatBoostClassifier  # type: ignore

        cands.append(
            {
                "label": "p3_catboost_reg",
                "model_name": "catboost",
                "estimator": _tab_pipe(CatBoostClassifier(random_seed=seed, thread_count=2, verbose=0), use_interact=True),
                "param_dist": {"clf__iterations": [150, 260], "clf__depth": [3, 4, 5], "clf__learning_rate": [0.02, 0.05], "clf__l2_leaf_reg": [3.0, 8.0]},
                "n_iter": 4,
            }
        )
    return cands


def optimize_task_phase3(
    task_id: str,
    opt_cfg: dict[str, Any],
    p4_cfg: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Run Phase 3 optimization for one task using CV+Validation selection ONLY and safe baseline protection."""
    spec = get_task_spec(task_id)
    data = load_task_artifacts(spec, p4_cfg, root)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    feat_names = data["feature_names"]
    seed = int(opt_cfg["random_seed"])
    min_sens = float(opt_cfg["min_sensitivity_by_task"].get(task_id, 0.78))
    is_ptbxl = task_id == "ecg_abnormality_ptbxl"
    is_tiny = len(y_tr) < 80

    cv_splits = _build_splits = _make_cv(y_tr, task_id, data["train_groups"], seed)
    pos_ratio = float(np.mean(y_tr))
    blueprints = _build_phase3_candidates(task_id, feat_names, len(y_tr), pos_ratio, seed)

    records: list[dict[str, Any]] = []
    fitted: dict[str, tuple[Any, np.ndarray, float, float, float]] = {}

    for bp in blueprints:
        lbl = bp["label"]
        t0 = time.perf_counter()
        print(f"  -> [{task_id}] tuning {lbl}...", flush=True)
        inner = StratifiedGroupKFold(n_splits=3) if (is_ptbxl and data["train_groups"] is not None) else StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        inner_splits = (
            list(inner.split(X_tr, y_tr, groups=data["train_groups"]))[:2]
            if (is_ptbxl and data["train_groups"] is not None)
            else list(inner.split(X_tr, y_tr))
        )
        combos = int(np.prod([len(v) for v in bp["param_dist"].values()]))
        rs = RandomizedSearchCV(
            bp["estimator"],
            param_distributions=bp["param_dist"],
            n_iter=min(int(bp["n_iter"]), combos),
            scoring="roc_auc",
            cv=inner_splits,
            random_state=seed,
            n_jobs=1,
        )
        rs.fit(X_tr, y_tr)
        best_est = rs.best_estimator_

        cv_auc_m, cv_auc_s, cv_bal_m, cv_bal_s = _cv_metrics(best_est, X_tr, y_tr, _build_splits)
        best_est.fit(X_tr, y_tr)
        dur = round(time.perf_counter() - t0, 3)

        val_probs = best_est.predict_proba(X_va)[:, 1]
        val_m = compute_binary_metrics(y_va, (val_probs >= 0.50).astype(int), val_probs)
        val_auc = float(val_m["roc_auc"] or 0.5)
        val_bal = float(val_m["balanced_accuracy"] or 0.5)
        sel_score = round(0.45 * cv_auc_m + 0.45 * val_auc + 0.10 * val_bal - 0.35 * cv_auc_s, 6)

        records.append(
            {
                "candidate_label": lbl,
                "model_name": bp["model_name"],
                "hyperparameters": {k: str(v) if not isinstance(v, (int, float, bool, str, type(None))) else v for k, v in rs.best_params_.items()},
                "cv_roc_auc_mean": cv_auc_m,
                "cv_roc_auc_std": cv_auc_s,
                "cv_bal_acc_mean": cv_bal_m,
                "validation_metrics": val_m,
                "selection_score": sel_score,
                "train_duration_sec": dur,
            }
        )
        fitted[lbl] = (best_est, val_probs, sel_score, cv_auc_m, cv_auc_s)
        print(f"     done ({dur}s) | CV AUC={cv_auc_m:.4f}+/-{cv_auc_s:.4f} | Val AUC={val_auc:.4f} Acc={val_m['accuracy']:.4f}", flush=True)
        gc.collect()

    # Include currently active saved model in the CV + validation race so nothing regresses!
    task_root = root / "saved_models" / task_id
    sel_dir = task_root / "selected_model"
    bak_dir = task_root / "previous_phase4_baseline"
    existing_bundle = load_trained_artifact(sel_dir) if (sel_dir / "model_bundle.joblib").is_file() else None
    existing_meta = json.loads((sel_dir / "model_metadata.json").read_text(encoding="utf-8")) if (sel_dir / "model_metadata.json").is_file() else {}
    existing_sel_score = -1.0
    if existing_bundle is not None and len(existing_bundle.transformed_feature_names) == X_tr.shape[1]:
        try:
            ref_est = clone(existing_bundle.estimator)
            cv_am, cv_as, cv_bm, _ = _cv_metrics(ref_est, X_tr, y_tr, _build_splits)
            ref_est.fit(X_tr, y_tr)
            rvp = ref_est.predict_proba(X_va)[:, 1]
            rvm = compute_binary_metrics(y_va, (rvp >= 0.50).astype(int), rvp)
            r_auc = float(rvm["roc_auc"] or 0.5)
            r_bal = float(rvm["balanced_accuracy"] or 0.5)
            existing_sel_score = round(0.45 * cv_am + 0.45 * r_auc + 0.10 * r_bal - 0.35 * cv_as, 6)
            ref_lbl = f"existing_baseline_{existing_bundle.model_name}"
            records.append(
                {
                    "candidate_label": ref_lbl,
                    "model_name": existing_bundle.model_name,
                    "hyperparameters": existing_bundle.hyperparameters,
                    "cv_roc_auc_mean": cv_am,
                    "cv_roc_auc_std": cv_as,
                    "cv_bal_acc_mean": cv_bm,
                    "validation_metrics": rvm,
                    "selection_score": existing_sel_score,
                    "train_duration_sec": 0.0,
                }
            )
            fitted[ref_lbl] = (ref_est, rvp, existing_sel_score, cv_am, cv_as)
        except Exception:
            existing_sel_score = -1.0

    # Ensembles (not built for tiny echo n=51 or 279-feature PTB-XL where TreeExplainer keeps SHAP <6ms/rec)
    if not is_tiny and not is_ptbxl:
        singles_only = [r for r in records if not r["candidate_label"].startswith("existing_baseline_")]
        top3 = sorted(singles_only, key=lambda r: r["selection_score"], reverse=True)[:3]
        top3_ests = [(r["candidate_label"], fitted[r["candidate_label"]][0]) for r in top3]
        ens_defs: list[tuple[str, str, Any]] = [
            ("p3_soft_voting_top3", "soft_voting_ensemble", VotingClassifier(estimators=top3_ests, voting="soft")),
        ]
        if len(y_tr) >= 300:
            ens_defs.append(
                (
                    "p3_stacking_top3",
                    "stacking_ensemble",
                    StackingClassifier(estimators=top3_ests, final_estimator=LogisticRegression(C=0.5, random_state=seed), cv=5, n_jobs=1),
                )
            )

        for e_lbl, e_mname, e_est in ens_defs:
            t0 = time.perf_counter()
            print(f"  -> [{task_id}] evaluating {e_lbl}...", flush=True)
            eval_splits = _build_splits[:3] if is_ptbxl else _build_splits
            cv_am, cv_as, cv_bm, _ = _cv_metrics(e_est, X_tr, y_tr, eval_splits)
            e_est.fit(X_tr, y_tr)
            dur = round(time.perf_counter() - t0, 3)
            vp = e_est.predict_proba(X_va)[:, 1]
            vm = compute_binary_metrics(y_va, (vp >= 0.50).astype(int), vp)
            sel_s = round(0.45 * cv_am + 0.45 * float(vm["roc_auc"] or 0.5) + 0.10 * float(vm["balanced_accuracy"] or 0.5) - 0.35 * cv_as, 6)
            records.append(
                {
                    "candidate_label": e_lbl,
                    "model_name": e_mname,
                    "hyperparameters": {"members": [m[0] for m in top3_ests]},
                    "cv_roc_auc_mean": cv_am,
                    "cv_roc_auc_std": cv_as,
                    "cv_bal_acc_mean": cv_bm,
                    "validation_metrics": vm,
                    "selection_score": sel_s,
                    "train_duration_sec": dur,
                }
            )
            fitted[e_lbl] = (e_est, vp, sel_s, cv_am, cv_as)
            print(f"     done ({dur}s) | CV AUC={cv_am:.4f}+/-{cv_as:.4f} | Val AUC={vm['roc_auc']:.4f} Acc={vm['accuracy']:.4f}", flush=True)

    # Promote ONLY if a new candidate strictly outperforms existing baseline by > 0.002 selection_score
    best_new = max(
        (r for r in records if not r["candidate_label"].startswith("existing_baseline_")),
        key=lambda r: r["selection_score"],
    )
    promoted = best_new["selection_score"] > (existing_sel_score + 0.002)
    winner = best_new if promoted else next((r for r in records if r["candidate_label"].startswith("existing_baseline_")), best_new)

    if promoted:
        if sel_dir.is_dir() and not bak_dir.is_dir():
            shutil.copytree(sel_dir, bak_dir)
        pre_p3_bak = task_root / "phase3_pre_opt_backup"
        if sel_dir.is_dir() and not pre_p3_bak.is_dir():
            shutil.copytree(sel_dir, pre_p3_bak)
        win_lbl = winner["candidate_label"]
        win_est, win_vp, _, win_cva, win_cvs = fitted[win_lbl]
        thr_rep = _select_bounded_threshold(y_va, win_vp, min_sens, is_tiny=is_tiny)
        frozen_thr = float(thr_rep["selected_threshold"])
        test_probs = win_est.predict_proba(X_te)[:, 1]
        test_sel = compute_binary_metrics(y_te, (test_probs >= frozen_thr).astype(int), test_probs)
        test_def = compute_binary_metrics(y_te, (test_probs >= 0.50).astype(int), test_probs)
        test_cis = bootstrap_binary_confidence_intervals(
            y_te,
            (test_probs >= frozen_thr).astype(int),
            test_probs,
            group_ids=data["test_groups"],
            n_resamples=300,
            confidence_level=0.95,
            random_state=seed,
        )
        external_eval = None
        if data["external_data"] is not None:
            X_ext, y_ext = data["external_data"]
            ext_p = win_est.predict_proba(X_ext)[:, 1]
            ext_p_sae, pi_est = saerens_em_prior_adapt(ext_p, source_prior_pos=pos_ratio)
            external_eval = {
                "cohort": "z_alizadeh_sani_tehran_harmonized",
                "n_records": int(len(y_ext)),
                "metrics_at_frozen_threshold": compute_binary_metrics(y_ext, (ext_p >= frozen_thr).astype(int), ext_p),
                "unsupervised_saerens_em_adaptation": {
                    "estimated_target_prevalence_zero_labels": pi_est,
                    "metrics_at_frozen_threshold": compute_binary_metrics(y_ext, (ext_p_sae >= frozen_thr).astype(int), ext_p_sae),
                },
            }

        version = f"phase3-opt-{data['fingerprint'][:8]}"
        bundle = ShiftGuardModelBundle(
            task_id=task_id,
            model_name=winner["model_name"],
            model_version=version,
            preprocessor=data["preprocessor"],
            estimator=win_est,
            raw_input_columns=data["raw_input_columns"],
            transformed_feature_names=feat_names,
            label_mapping=data["label_mapping"],
            selected_threshold=frozen_thr,
            score_kind="probability",
            dataset_fingerprint=data["fingerprint"],
            hyperparameters=winner["hyperparameters"],
            random_seed=seed,
            selection_status="selected",
        )
        save_trained_artifact(
            sel_dir,
            bundle,
            {
                "mode": "phase3_optimized",
                "candidate_label": win_lbl,
                "cv_roc_auc_mean": win_cva,
                "cv_roc_auc_std": win_cvs,
                "validation_metrics": winner["validation_metrics"],
                "threshold_selection": thr_rep,
                "test_metrics_at_selected_threshold": test_sel,
                "test_metrics_at_default_threshold": test_def,
                "test_bootstrap_ci": test_cis,
                "external_validation": external_eval,
                "train_duration_sec": winner["train_duration_sec"],
                "split_counts": data["split_metadata"].get("counts", {}),
            },
        )
    else:
        version = str(existing_meta.get("model_version") or "preserved")
        thr_rep = existing_meta.get("threshold_selection") or {}
        test_sel = existing_meta.get("test_metrics_at_selected_threshold") or {}
        test_def = existing_meta.get("test_metrics_at_default_threshold") or {}
        test_cis = existing_meta.get("test_bootstrap_ci") or {}
        external_eval = existing_meta.get("external_validation")

    p4_task_summary = {
        "task_id": task_id,
        "task_name": spec.task_name,
        "dataset_source": spec.dataset_source,
        "mode": "phase3_optimized" if promoted else str(existing_meta.get("mode") or "preserved_baseline"),
        "dataset_fingerprint": data["fingerprint"],
        "selected_model": winner["model_name"],
        "selected_candidate_label": winner["candidate_label"],
        "selected_model_version": version,
        "selected_artifact_dir": f"saved_models/{task_id}/selected_model",
        "selected_artifact_file": f"saved_models/{task_id}/selected_model/model_bundle.joblib",
        "promoted_over_baseline": promoted,
        "threshold_selection": thr_rep,
        "test_metrics_at_selected_threshold": test_sel,
        "test_metrics_at_default_threshold": test_def,
        "test_bootstrap_95ci": test_cis,
        "external_validation": external_eval,
        "candidates": [
            {
                "experiment_id": f"P3-{i:02d}",
                "model_name": r["candidate_label"],
                "algorithm": r["model_name"],
                "selection_status": "selected" if r["candidate_label"] == winner["candidate_label"] else "candidate",
                "cv_roc_auc_mean": r["cv_roc_auc_mean"],
                "cv_roc_auc_std": r["cv_roc_auc_std"],
                "validation_metrics": r["validation_metrics"],
                "selection_score": r["selection_score"],
                "train_duration_sec": r["train_duration_sec"],
                "best_hyperparameters": r["hyperparameters"],
            }
            for i, r in enumerate(records, 1)
        ],
    }
    p4_task_path = root / p4_cfg["paths"]["reports_dir"] / f"{task_id}_summary.json"
    p4_task_path.write_text(json.dumps(p4_task_summary, indent=2), encoding="utf-8")
    sync_phase4_master_reports(root, mode="phase3_optimized")
    return p4_task_summary


def run_phase3_optimisation(
    tasks_filter: list[str] | None = None,
    skip_reliability_xai: bool = False,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute complete Phase 3 model comparison, conditional promotion, reliability/XAI sync & forensic checks."""
    root = root_dir or PROJECT_ROOT
    opt_cfg = load_optimization_config(root / "configs" / "phase_optimization.json")
    p4_cfg = load_phase4_config(root / "configs" / "phase4_training.json")

    out_dir = root / "reports" / "phase3_opt"
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_snap = capture_baseline_snapshot(out_dir / "phase3_baseline_snapshot.json", root_dir=root)

    target_tasks = tasks_filter or list_supported_task_ids(include_exploratory=True)
    task_results: dict[str, Any] = {}
    for tid in target_tasks:
        print(f"=== Phase 3 Optimization: {tid} ===", flush=True)
        task_results[tid] = optimize_task_phase3(tid, opt_cfg, p4_cfg, root)

    forensics = investigate_cross_hospital_generalization(root_dir=root)
    rel_summary = None
    xai_summary = None
    if not skip_reliability_xai:
        rel_summary = run_all_phase5_reliability(mode="quick", resume=False)
        xai_summary = run_all_phase6_xai(cfg=load_phase6_config(), mode="quick", resume=False)

    final_bundle = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline_snapshot": baseline_snap,
        "tasks": task_results,
        "cross_hospital_forensics": forensics,
        "reliability_refreshed": rel_summary is not None,
        "xai_refreshed": xai_summary is not None,
    }
    (out_dir / "phase3_results.json").write_text(json.dumps(final_bundle, indent=2), encoding="utf-8")
    return final_bundle
