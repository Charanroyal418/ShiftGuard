"""Reproducible Phase 4 model training, tuning, selection, threshold freezing, and test evaluation."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold

from model_evaluation.metrics import (
    bootstrap_binary_confidence_intervals,
    compute_binary_metrics,
    select_validation_threshold,
)
from model_evaluation.visualizations import (
    plot_confusion_matrix_heatmap,
    plot_imbalance_comparison,
    plot_roc_and_pr_curves,
    plot_training_times,
    plot_validation_model_comparison,
)
from model_training.artifacts import ShiftGuardModelBundle, save_trained_artifact
from model_training.imbalance import evaluate_imbalance_strategies_cv
from model_training.model_zoo import MODEL_SPECS, build_estimator, get_param_grid
from model_training.task_registry import BlockedTaskError, TaskSpec, get_task_spec, list_supported_task_ids
from model_training.tracking import LocalExperimentTracker


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_phase4_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (PROJECT_ROOT / "configs" / "phase4_training.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _compute_dataset_fingerprint(bundle_dir: Path, X_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray) -> str:
    h = hashlib.sha256()
    split_file = bundle_dir / "split_metadata.json"
    if split_file.is_file():
        h.update(split_file.read_bytes())
    h.update(f"{X_tr.shape}|{X_va.shape}|{X_te.shape}".encode("utf-8"))
    return h.hexdigest()[:16]


def _load_ptbxl_patient_groups(
    root: Path,
    train_len: int,
    test_len: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load exact patient_id group arrays matching Phase 3 PTB-XL train/test ordering."""
    meta_path = root / "datasets" / "processed" / "ptbxl_structured_metadata.csv"
    unig_path = root / "datasets" / "raw" / "ecg" / "unig_features.csv"
    if not meta_path.is_file() or not unig_path.is_file():
        return None, None

    meta_df = pd.read_csv(meta_path, usecols=["ecg_id", "patient_id", "strat_fold"])
    unig_ids = pd.read_csv(unig_path, usecols=["ecg_id"])
    merged = meta_df.merge(unig_ids, on="ecg_id", how="inner")

    train_groups = merged.loc[merged["strat_fold"].isin([1, 2, 3, 4, 5, 6, 7, 8]), "patient_id"].to_numpy()
    test_groups = merged.loc[merged["strat_fold"].isin([10]), "patient_id"].to_numpy()
    if len(train_groups) != train_len or len(test_groups) != test_len:
        raise ValueError(
            f"PTB-XL patient group alignment mismatch: expected train={train_len}, test={test_len}, "
            f"got train={len(train_groups)}, test={len(test_groups)}."
        )
    return train_groups, test_groups


def load_task_artifacts(spec: TaskSpec, cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    """Load and validate Phase 3 artifacts for a supported task."""
    if spec.status in {"blocked_clinical_data_required", "deferred"} or not spec.model_ready_subdir:
        raise BlockedTaskError(spec.blocker_details or f"Task '{spec.task_id}' is {spec.status} and cannot be trained.")

    bundle_dir = root / cfg["paths"]["model_ready_dir"] / spec.model_ready_subdir
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Phase 3 model-ready directory missing for task '{spec.task_id}': {bundle_dir}")

    X_train = np.load(bundle_dir / "X_train.npy")
    X_val = np.load(bundle_dir / "X_val.npy")
    X_test = np.load(bundle_dir / "X_test.npy")
    y_train = np.load(bundle_dir / "y_train.npy")
    y_val = np.load(bundle_dir / "y_val.npy")
    y_test = np.load(bundle_dir / "y_test.npy")
    preprocessor = joblib.load(bundle_dir / "preprocessor.joblib")
    feature_names = json.loads((bundle_dir / "feature_names.json").read_text(encoding="utf-8"))
    schema_info = json.loads((bundle_dir / "schema.json").read_text(encoding="utf-8"))
    label_mapping = json.loads((bundle_dir / "label_mapping.json").read_text(encoding="utf-8"))
    split_metadata = json.loads((bundle_dir / "split_metadata.json").read_text(encoding="utf-8"))

    assert X_train.shape[0] == len(y_train) and X_val.shape[0] == len(y_val) and X_test.shape[0] == len(y_test)
    assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1] == len(feature_names)

    train_groups, test_groups = (None, None)
    if spec.task_id == "ecg_abnormality_ptbxl":
        train_groups, test_groups = _load_ptbxl_patient_groups(root, len(y_train), len(y_test))

    external_data = None
    if spec.external_validation_available:
        ext_x_path = bundle_dir / "X_external_z_alizadeh.npy"
        ext_y_path = bundle_dir / "y_external_z_alizadeh.npy"
        if ext_x_path.is_file() and ext_y_path.is_file():
            external_data = (np.load(ext_x_path), np.load(ext_y_path))

    raw_cols = schema_info.get("raw_input_columns") or schema_info.get("harmonized_columns") or []
    return {
        "bundle_dir": bundle_dir,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "raw_input_columns": raw_cols,
        "schema_info": schema_info,
        "label_mapping": label_mapping,
        "split_metadata": split_metadata,
        "fingerprint": _compute_dataset_fingerprint(bundle_dir, X_train, X_val, X_test),
        "train_groups": train_groups,
        "test_groups": test_groups,
        "external_data": external_data,
    }


def _extract_scores(estimator: Any, X: np.ndarray) -> tuple[np.ndarray | None, str]:
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        return np.asarray(proba[:, 1], dtype=float), "probability"
    if hasattr(estimator, "decision_function"):
        dec = estimator.decision_function(X)
        return np.asarray(dec, dtype=float), "decision_function"
    return None, "none"


def _build_cv_splitter(
    y_train: np.ndarray,
    cv_folds: int,
    seed: int,
    train_groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    min_class = int(min((y_train == 0).sum(), (y_train == 1).sum()))
    n_splits = max(2, min(cv_folds, min_class))
    if train_groups is not None and len(np.unique(train_groups)) >= n_splits:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(cv.split(np.zeros(len(y_train)), y_train, groups=train_groups))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y_train)), y_train))


def train_and_tune_single_model(
    spec: TaskSpec,
    data: dict[str, Any],
    model_name: str,
    cfg: dict[str, Any],
    mode: str = "quick",
    root: Path | None = None,
) -> tuple[dict[str, Any], np.ndarray | None, Any]:
    """Tune hyperparameters on CV(train) ONLY and evaluate candidate on validation split."""
    root_dir = root or PROJECT_ROOT
    seed = int(cfg["random_seed"])
    mode_cfg = cfg["modes"][mode]
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    is_large = len(y_train) > 5000
    n_folds = int(mode_cfg["ptbxl_cv_folds"] if is_large else mode_cfg["cv_folds"])
    cv_splits = _build_cv_splitter(y_train, n_folds, seed, data["train_groups"])

    t0 = time.perf_counter()
    base_est = build_estimator(model_name, random_state=seed)
    grid = get_param_grid(model_name, mode=mode, is_large_dataset=is_large)
    total_combos = int(np.prod([len(v) for v in grid.values()]))
    print(f"  -> [{model_name}] training & {len(cv_splits)}-fold CV ({total_combos} config(s), n_train={len(y_train)})...", flush=True)

    if model_name == "dummy" or total_combos <= 1:
        best_est = base_est.fit(X_train, y_train)
        best_params = grid if model_name != "dummy" else {"strategy": "prior"}
        cv_roc_mean = 0.50
        tuning_candidates = []
    else:
        n_iter = int(mode_cfg["n_iter"])
        if mode == "full" and total_combos > n_iter:
            search = RandomizedSearchCV(
                estimator=base_est,
                param_distributions=grid,
                n_iter=n_iter,
                scoring="roc_auc",
                cv=cv_splits,
                random_state=seed,
                n_jobs=1,
                refit=True,
            )
        else:
            search = GridSearchCV(
                estimator=base_est,
                param_grid=grid,
                scoring="roc_auc",
                cv=cv_splits,
                n_jobs=1,
                refit=True,
            )
        search.fit(X_train, y_train)
        best_est = search.best_estimator_
        best_params = search.best_params_
        cv_roc_mean = round(float(search.best_score_), 6)
        tuning_candidates = [
            {
                "params": p,
                "cv_roc_auc_mean": round(float(m), 6),
                "cv_roc_auc_std": round(float(s), 6),
            }
            for p, m, s in zip(
                search.cv_results_["params"],
                search.cv_results_["mean_test_score"],
                search.cv_results_["std_test_score"],
            )
        ]

    duration = round(time.perf_counter() - t0, 3)

    val_scores, score_kind = _extract_scores(best_est, X_val)
    val_preds = np.asarray(best_est.predict(X_val), dtype=int)
    val_metrics = compute_binary_metrics(y_val, val_preds, val_scores)
    print(f"  <- [{model_name}] done in {duration}s | val ROC-AUC={val_metrics['roc_auc']}", flush=True)

    mspec = MODEL_SPECS[model_name]
    result = {
        "task_id": spec.task_id,
        "model_name": model_name,
        "model_family": mspec.family,
        "why_selected": mspec.why_selected,
        "preprocessing_requirements": mspec.preprocessing_requirements,
        "limitations": mspec.limitations,
        "mode": mode,
        "dataset_fingerprint": data["fingerprint"],
        "cv_folds": len(cv_splits),
        "patient_aware_cv": data["train_groups"] is not None,
        "cv_roc_auc_mean": cv_roc_mean,
        "best_hyperparameters": best_params,
        "tuning_candidates": tuning_candidates,
        "train_duration_sec": duration,
        "validation_metrics": val_metrics,
        "score_kind": score_kind,
        "selection_status": "baseline_candidate",
    }

    # Save candidate artifact metadata & joblib so every trained candidate can be inspected.
    cand_dir = root_dir / cfg["paths"]["saved_models_dir"] / spec.task_id / "candidates" / model_name
    bundle = ShiftGuardModelBundle(
        task_id=spec.task_id,
        model_name=model_name,
        model_version=f"phase4-{mode}-{data['fingerprint'][:8]}",
        preprocessor=data["preprocessor"],
        estimator=best_est,
        raw_input_columns=data["raw_input_columns"],
        transformed_feature_names=data["feature_names"],
        label_mapping=data["label_mapping"],
        selected_threshold=0.50 if score_kind == "probability" else 0.0,
        score_kind=score_kind,
        dataset_fingerprint=data["fingerprint"],
        hyperparameters=best_params,
        random_seed=seed,
        selection_status="baseline_candidate",
    )
    artifact_path = save_trained_artifact(
        cand_dir,
        bundle,
        extra_metadata={
            "mode": mode,
            "cv_roc_auc_mean": cv_roc_mean,
            "validation_metrics": val_metrics,
            "train_duration_sec": duration,
            "limitations": list(spec.limitations) + [mspec.limitations],
        },
    )
    result["artifact_dir"] = str(cand_dir)
    result["artifact_file"] = str(artifact_path)
    return result, val_scores, best_est


def run_task_experiments(
    task_id: str,
    cfg: dict[str, Any] | None = None,
    mode: str = "quick",
    models_filter: list[str] | None = None,
    resume: bool = False,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all baseline models + tuning + validation selection + untouched test evaluation for a task."""
    root = root_dir or PROJECT_ROOT
    config = cfg or load_phase4_config(root / "configs" / "phase4_training.json")
    spec = get_task_spec(task_id)

    tracker = LocalExperimentTracker(
        root / config["paths"]["experiments_csv"],
        root / config["paths"]["experiments_json"],
    )

    if spec.status in {"blocked_clinical_data_required", "deferred"}:
        tracker.record(
            {
                "task_id": task_id,
                "dataset_fingerprint": "none",
                "mode": mode,
                "model_name": "none",
                "status": spec.status,
                "selection_status": "blocked_or_deferred",
                "error_details": spec.blocker_details,
            }
        )
        raise BlockedTaskError(spec.blocker_details)

    data = load_task_artifacts(spec, config, root)
    summary_path = root / config["paths"]["reports_dir"] / f"{task_id}_summary.json"
    if resume and summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing.get("dataset_fingerprint") == data["fingerprint"] and existing.get("mode") == mode:
            return existing

    models_to_run = [m for m in spec.supported_models if not models_filter or m in models_filter]
    if not models_to_run:
        raise ValueError(f"No valid models selected for '{task_id}'. Supported: {spec.supported_models}")

    candidate_results: list[dict[str, Any]] = []
    val_scores_map: dict[str, np.ndarray] = {}
    fitted_estimators: dict[str, Any] = {}

    for mname in models_to_run:
        res, v_scores, est = train_and_tune_single_model(spec, data, mname, config, mode=mode, root=root)
        candidate_results.append(res)
        if v_scores is not None:
            val_scores_map[mname] = v_scores
        fitted_estimators[mname] = est

    # Select best non-dummy model strictly on validation criteria (ROC-AUC -> PR-AUC -> Balanced Acc).
    selectable = [r for r in candidate_results if r["model_name"] != "dummy"] or candidate_results

    def _selection_key(row: dict[str, Any]) -> tuple[float, float, float]:
        vm = row["validation_metrics"]
        return (
            float(vm.get("roc_auc") or 0.0),
            float(vm.get("pr_auc") or 0.0),
            float(vm.get("balanced_accuracy") or 0.0),
        )

    best_row = max(selectable, key=_selection_key)
    selected_name = best_row["model_name"]
    selected_est = fitted_estimators[selected_name]
    selected_val_scores = val_scores_map.get(selected_name)

    # Optimize & freeze operating threshold strictly on validation predictions.
    t_policy = config["threshold_policy"]
    if selected_val_scores is not None and best_row["score_kind"] != "none":
        thr_report = select_validation_threshold(
            data["y_val"],
            selected_val_scores,
            min_sensitivity=float(t_policy["min_sensitivity"]),
            score_kind=best_row["score_kind"],
        )
        frozen_threshold = float(thr_report["selected_threshold"])
    else:
        frozen_threshold = float(t_policy["fallback_threshold"])
        thr_report = {
            "selected_threshold": frozen_threshold,
            "default_threshold": frozen_threshold,
            "selection_rationale": "Fallback threshold used (estimator does not emit continuous scores).",
        }

    # Final untouched test evaluation using FROZEN selected model and threshold.
    test_scores, test_score_kind = _extract_scores(selected_est, data["X_test"])
    if test_scores is not None and test_score_kind != "none":
        test_preds = (test_scores >= frozen_threshold).astype(int)
        test_preds_default = (test_scores >= (0.50 if test_score_kind == "probability" else 0.0)).astype(int)
    else:
        test_preds = np.asarray(selected_est.predict(data["X_test"]), dtype=int)
        test_preds_default = test_preds

    test_metrics = compute_binary_metrics(data["y_test"], test_preds, test_scores)
    test_metrics_default = compute_binary_metrics(data["y_test"], test_preds_default, test_scores)
    boot_cfg = config["bootstrap"]
    test_cis = bootstrap_binary_confidence_intervals(
        data["y_test"],
        test_preds,
        test_scores,
        group_ids=data["test_groups"],
        n_resamples=int(boot_cfg["n_resamples"]),
        confidence_level=float(boot_cfg["confidence_level"]),
        random_state=int(config["random_seed"]),
    )

    # Optional independent external validation (only when compatible & untouched).
    external_eval = None
    if data["external_data"] is not None:
        X_ext, y_ext = data["external_data"]
        ext_scores, ext_kind = _extract_scores(selected_est, X_ext)
        ext_preds = (ext_scores >= frozen_threshold).astype(int) if (ext_scores is not None and ext_kind != "none") else selected_est.predict(X_ext)
        external_eval = {
            "cohort": "z_alizadeh_sani_tehran_harmonized",
            "n_records": int(len(y_ext)),
            "metrics_at_frozen_threshold": compute_binary_metrics(y_ext, ext_preds, ext_scores),
        }

    # Optional class imbalance comparison strictly on training CV folds.
    imb_rows: list[dict[str, Any]] = []
    if task_id in config["imbalance_comparison"]["enabled_tasks"]:
        imb_model = "logistic_regression" if "logistic_regression" in models_to_run else selected_name
        imb_rows = evaluate_imbalance_strategies_cv(
            data["X_train"],
            data["y_train"],
            model_name=imb_model,
            strategies=tuple(config["imbalance_comparison"]["strategies"]),
            cv_folds=int(config["modes"][mode]["cv_folds"]),
            groups=data["train_groups"],
            random_state=int(config["random_seed"]),
        )

    # Persist selected model artifact under saved_models/<task_id>/selected_model/
    sel_dir = root / config["paths"]["saved_models_dir"] / task_id / "selected_model"
    sel_bundle = ShiftGuardModelBundle(
        task_id=task_id,
        model_name=selected_name,
        model_version=f"phase4-{mode}-{data['fingerprint'][:8]}",
        preprocessor=data["preprocessor"],
        estimator=selected_est,
        raw_input_columns=data["raw_input_columns"],
        transformed_feature_names=data["feature_names"],
        label_mapping=data["label_mapping"],
        selected_threshold=frozen_threshold,
        score_kind=best_row["score_kind"],
        dataset_fingerprint=data["fingerprint"],
        hyperparameters=best_row["best_hyperparameters"],
        random_seed=int(config["random_seed"]),
        selection_status="selected",
    )
    sel_artifact_path = save_trained_artifact(
        sel_dir,
        sel_bundle,
        extra_metadata={
            "mode": mode,
            "cv_roc_auc_mean": best_row["cv_roc_auc_mean"],
            "validation_metrics": best_row["validation_metrics"],
            "threshold_selection": thr_report,
            "test_metrics_at_selected_threshold": test_metrics,
            "test_metrics_at_default_threshold": test_metrics_default,
            "test_bootstrap_ci": test_cis,
            "external_validation": external_eval,
            "train_duration_sec": best_row["train_duration_sec"],
            "split_counts": data["split_metadata"].get("counts"),
        },
    )

    # Save frozen test predictions CSV for future Phase 5 calibration/reliability analysis.
    pred_df = pd.DataFrame(
        {
            "y_true": data["y_test"],
            "y_pred_selected_threshold": test_preds,
            "y_pred_default_threshold": test_preds_default,
            "raw_score": test_scores if test_scores is not None else np.nan,
        }
    )
    pred_df.to_csv(sel_dir / "test_predictions.csv", index=False)

    # Generate task plots strictly from actual validation & frozen test outputs.
    plots_dir = root / config["paths"]["plots_dir"]
    plots = {
        "validation_comparison": plot_validation_model_comparison(
            task_id, candidate_results, plots_dir / f"{task_id}_val_comparison.png"
        ),
        "roc_pr_curves": plot_roc_and_pr_curves(
            task_id,
            data["y_val"],
            val_scores_map,
            selected_name,
            data["y_test"],
            test_scores,
            plots_dir / f"{task_id}_roc_pr_curves.png",
        ),
        "test_confusion_matrix": plot_confusion_matrix_heatmap(
            task_id,
            selected_name,
            test_metrics["confusion_matrix"],
            plots_dir / f"{task_id}_test_confusion_matrix.png",
        ),
        "training_times": plot_training_times(
            task_id, candidate_results, plots_dir / f"{task_id}_training_time.png"
        ),
    }
    if imb_rows:
        imb_plot = plot_imbalance_comparison(task_id, imb_rows, plots_dir / f"{task_id}_imbalance_cv.png")
        if imb_plot:
            plots["imbalance_comparison"] = imb_plot

    # Update selection status and log all candidate experiments in tracker.
    for row in candidate_results:
        is_sel = row["model_name"] == selected_name
        row["selection_status"] = "selected" if is_sel else "baseline_candidate"
        tracker.record(
            {
                "task_id": task_id,
                "dataset_fingerprint": data["fingerprint"],
                "mode": mode,
                "model_name": row["model_name"],
                "status": "completed",
                "selection_status": row["selection_status"],
                "train_duration_sec": row["train_duration_sec"],
                "cv_roc_auc_mean": row["cv_roc_auc_mean"],
                "validation_metrics": row["validation_metrics"],
                "test_metrics": test_metrics if is_sel else None,
                "selected_threshold": frozen_threshold if is_sel else "",
                "hyperparameters": row["best_hyperparameters"],
                "artifact_dir": str(sel_dir) if is_sel else row["artifact_dir"],
            }
        )

    task_summary = {
        "task_id": task_id,
        "task_name": spec.task_name,
        "clinical_objective": spec.clinical_objective,
        "dataset_source": spec.dataset_source,
        "dataset_fingerprint": data["fingerprint"],
        "split_counts": data["split_metadata"].get("counts"),
        "feature_count": len(data["feature_names"]),
        "mode": mode,
        "selected_model": selected_name,
        "selected_artifact_dir": str(sel_dir),
        "selected_artifact_file": str(sel_artifact_path),
        "threshold_selection": thr_report,
        "test_metrics_at_selected_threshold": test_metrics,
        "test_metrics_at_default_threshold": test_metrics_default,
        "test_bootstrap_95ci": test_cis,
        "external_validation": external_eval,
        "imbalance_cv_comparison": imb_rows,
        "candidates": candidate_results,
        "plots": plots,
        "limitations": list(spec.limitations),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(task_summary, indent=2), encoding="utf-8")
    return task_summary


def run_all_phase4_tasks(
    cfg: dict[str, Any] | None = None,
    mode: str = "quick",
    resume: bool = False,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all supported Phase 4 tasks and explicitly record blocked/deferred tasks."""
    root = root_dir or PROJECT_ROOT
    config = cfg or load_phase4_config(root / "configs" / "phase4_training.json")
    tracker = LocalExperimentTracker(
        root / config["paths"]["experiments_csv"],
        root / config["paths"]["experiments_json"],
    )

    supported_summaries: dict[str, Any] = {}
    for tid in list_supported_task_ids(include_exploratory=True):
        print(f"=== Training & Evaluating Phase 4 Task: {tid} (mode={mode}) ===", flush=True)
        supported_summaries[tid] = run_task_experiments(
            tid, cfg=config, mode=mode, resume=resume, root_dir=root
        )

    blocked_or_deferred = {}
    for tid in ("acute_mi_vs_panic_attack", "echonet_dynamic_lvef"):
        spec = get_task_spec(tid)
        tracker.record(
            {
                "task_id": tid,
                "dataset_fingerprint": "none",
                "mode": mode,
                "model_name": "none",
                "status": spec.status,
                "selection_status": "not_trained",
                "error_details": spec.blocker_details,
            }
        )
        blocked_or_deferred[tid] = {"status": spec.status, "reason": spec.blocker_details}

    master_report = {
        "mode": mode,
        "supported_tasks": supported_summaries,
        "blocked_or_deferred_tasks": blocked_or_deferred,
    }
    out_path = root / config["paths"]["reports_dir"] / "phase4_summary.json"
    out_path.write_text(json.dumps(master_report, indent=2), encoding="utf-8")
    return master_report
