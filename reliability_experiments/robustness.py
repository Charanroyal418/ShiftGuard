"""Phase 5 controlled robustness & synthetic stress-testing on copies of held-out data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_processing.pipeline_utils import build_feature_signature, split_train_val_test
from model_evaluation.metrics import compute_binary_metrics
from reliability_experiments.calibration import BinaryCalibrator
from reliability_experiments.ood import OODDetectorBundle, assess_raw_input_quality
from reliability_experiments.uncertainty import binary_predictive_entropy


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def reconstruct_raw_test_dataframe(
    task_id: str,
    raw_input_columns: list[str],
    expected_X_test: np.ndarray,
    preprocessor: Any,
    root_dir: Path | None = None,
) -> pd.DataFrame | None:
    """Deterministically reconstruct raw held-out test DataFrame matching Phase 3 exact split."""
    root = root_dir or PROJECT_ROOT
    test_df: pd.DataFrame | None = None

    if task_id in {"heart_disease_cleveland", "heart_disease_multisite"}:
        path = root / "datasets" / "processed" / "uci_heart_disease_cleaned.csv"
        if path.is_file():
            df = pd.read_csv(path).dropna(subset=["target_cad"]).copy()
            if task_id == "heart_disease_cleveland":
                df = df[df["site"] == "cleveland"].copy()
            df["_sig"] = build_feature_signature(df, raw_input_columns)
            strat_col = "_strat" if task_id == "heart_disease_multisite" else "target_cad"
            if task_id == "heart_disease_multisite":
                df["_strat"] = df["site"].astype(str) + "_" + df["target_cad"].astype(int).astype(str)
            _, _, test_df = split_train_val_test(
                df, target_col="target_cad", group_col="_sig", stratify_col=strat_col, random_state=42
            )

    elif task_id == "heart_disease_harmonized_external":
        path = root / "datasets" / "processed" / "uci_heart_disease_cleaned.csv"
        if path.is_file():
            uci = pd.read_csv(path).dropna(subset=["target_cad"]).copy()
            harm = pd.DataFrame(
                {
                    "site": uci["site"],
                    "age": pd.to_numeric(uci["age"], errors="coerce"),
                    "trestbps": pd.to_numeric(uci["trestbps"], errors="coerce"),
                    "sex": uci["sex"],
                    "fbs_gt_120": uci["fbs"],
                    "exertional_or_exercise_angina": uci["exang"],
                    "target_cad": uci["target_cad"].astype(int),
                }
            )
            harm["_sig"] = build_feature_signature(harm, raw_input_columns)
            harm["_strat"] = harm["site"].astype(str) + "_" + harm["target_cad"].astype(str)
            _, _, test_df = split_train_val_test(
                harm, target_col="target_cad", group_col="_sig", stratify_col="_strat", random_state=42
            )

    elif task_id == "z_alizadeh_sani_cad":
        path = root / "datasets" / "processed" / "external_z_alizadeh_sani_cleaned.csv"
        if path.is_file():
            work = pd.read_csv(path).dropna(subset=["target_cad"]).copy()
            work["Sex"] = work["Sex"].astype(str).str.strip().str.lower().replace({"fmale": "female"}).str.title()
            for col in work.select_dtypes(include=["object"]).columns:
                if col not in {"cohort", "patient_uid", "Cath"}:
                    nn = work[col].notna()
                    work.loc[nn, col] = work.loc[nn, col].astype(str).str.strip().str.lower()
            work["_sig"] = build_feature_signature(work, raw_input_columns)
            _, _, test_df = split_train_val_test(work, target_col="target_cad", group_col="_sig", random_state=42)

    elif task_id == "ecg_abnormality_ptbxl":
        meta_p = root / "datasets" / "processed" / "ptbxl_structured_metadata.csv"
        unig_p = root / "datasets" / "raw" / "ecg" / "unig_features.csv"
        if meta_p.is_file() and unig_p.is_file():
            meta_df = pd.read_csv(meta_p)
            unig_needed = [c for c in pd.read_csv(unig_p, nrows=0).columns if c == "ecg_id" or c in raw_input_columns]
            unig_df = pd.read_csv(unig_p, usecols=unig_needed)
            merged = meta_df.merge(unig_df, on="ecg_id", how="inner")
            merged["flag_baseline_drift"] = merged["baseline_drift"].notna().astype(int)
            merged["flag_static_noise"] = merged["static_noise"].notna().astype(int)
            merged["flag_burst_noise"] = merged["burst_noise"].notna().astype(int)
            merged["flag_electrodes_problems"] = merged["electrodes_problems"].notna().astype(int)
            merged["flag_pacemaker"] = merged["pacemaker"].notna().astype(int)
            test_df = merged[merged["strat_fold"] == 10].copy()

    elif task_id == "echo_post_mi_survival_baseline":
        path = root / "datasets" / "processed" / "uci_echocardiogram_cleaned.csv"
        if path.is_file():
            df = pd.read_csv(path).dropna(subset=["alive_at_1"]).copy()
            df["target_alive_at_1"] = df["alive_at_1"].astype(int)
            _, _, test_df = split_train_val_test(
                df, target_col="target_alive_at_1", group_col="echo_record_id", random_state=42
            )

    if test_df is None or len(test_df) != len(expected_X_test):
        return None
    aligned = test_df[raw_input_columns].reset_index(drop=True)
    recomputed = np.asarray(preprocessor.transform(aligned), dtype=np.float32)
    if not np.allclose(recomputed, expected_X_test, atol=1e-4, equal_nan=True):
        return None
    return aligned


def _evaluate_perturbed_raw(
    raw_copy: pd.DataFrame,
    y_eval: np.ndarray,
    raw_input_columns: list[str],
    task_id: str,
    bundle: Any,
    calibrator: BinaryCalibrator,
    ood_detector: OODDetectorBundle,
    entropy_threshold: float,
    baseline_roc_auc: float | None,
    baseline_bal_acc: float | None,
    perturbation_type: str,
    severity: str,
    is_synthetic: bool = True,
) -> dict[str, Any]:
    """Run perturbed copy through frozen preprocessor -> model -> calibrator -> OOD -> policy."""
    X_t = np.asarray(bundle.preprocessor.transform(raw_copy[raw_input_columns]), dtype=np.float32)
    if hasattr(bundle.estimator, "predict_proba"):
        raw_p = bundle.estimator.predict_proba(X_t)[:, 1]
    else:
        raw_p = bundle.estimator.predict(X_t).astype(float)
    cal_p = calibrator.predict_positive_proba(raw_p)
    preds = (cal_p >= bundle.selected_threshold).astype(int)

    ent = binary_predictive_entropy(cal_p)["entropy_norm"]
    ood_out = ood_detector.detect(X_t)
    qual = assess_raw_input_quality(raw_copy, raw_input_columns, task_id=task_id)

    abstain_mask = (
        (ent > entropy_threshold)
        | ood_out["is_ood_combined"]
        | np.array([q["input_quality_status"] != "PASS" for q in qual])
    )
    metrics_all = compute_binary_metrics(y_eval, preds, cal_p)
    accepted = ~abstain_mask
    acc_metrics = compute_binary_metrics(y_eval[accepted], preds[accepted], cal_p[accepted]) if accepted.any() else None

    deg_auc = (
        round((baseline_roc_auc or 0.0) - (metrics_all["roc_auc"] or 0.0), 4)
        if baseline_roc_auc is not None and metrics_all["roc_auc"] is not None
        else None
    )
    deg_bal = (
        round((baseline_bal_acc or 0.0) - (metrics_all["balanced_accuracy"] or 0.0), 4)
        if baseline_bal_acc is not None and metrics_all["balanced_accuracy"] is not None
        else None
    )
    return {
        "perturbation_type": perturbation_type,
        "severity": severity,
        "synthetic_stress_test": is_synthetic,
        "n_evaluated": int(len(y_eval)),
        "clean_roc_auc": baseline_roc_auc,
        "perturbed_roc_auc": metrics_all["roc_auc"],
        "roc_auc_degradation": deg_auc,
        "clean_balanced_accuracy": baseline_bal_acc,
        "perturbed_balanced_accuracy": metrics_all["balanced_accuracy"],
        "balanced_acc_degradation": deg_bal,
        "mean_entropy_norm": round(float(np.mean(ent)), 4),
        "mean_mahalanobis": round(float(np.mean(ood_out["mahalanobis_distance"])), 4),
        "abstention_rate": round(float(abstain_mask.mean()), 4),
        "accepted_count": int(accepted.sum()),
        "accepted_balanced_accuracy": acc_metrics["balanced_accuracy"] if acc_metrics else None,
        "limitations": "Controlled synthetic stress test on copy of held-out split; not real-world clinical incidence.",
    }


def run_robustness_suite(
    task_id: str,
    raw_test_df: pd.DataFrame,
    y_test: np.ndarray,
    raw_input_columns: list[str],
    bundle: Any,
    calibrator: BinaryCalibrator,
    ood_detector: OODDetectorBundle,
    entropy_threshold: float,
    mode_cfg: dict[str, Any],
    raw_numeric_cols: list[str] | None = None,
    raw_categorical_cols: list[str] | None = None,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Run reproducible missingness, measurement noise, unseen category, and synthetic shift tests."""
    max_rows = int(mode_cfg.get("max_robustness_eval_rows", 600))
    rng = np.random.default_rng(random_state)

    if len(raw_test_df) > max_rows:
        idx = np.sort(rng.choice(len(raw_test_df), size=max_rows, replace=False))
        work_df = raw_test_df.iloc[idx].reset_index(drop=True)
        work_y = np.asarray(y_test)[idx]
    else:
        work_df = raw_test_df.reset_index(drop=True)
        work_y = np.asarray(y_test)

    # Clean baseline
    X_clean = np.asarray(bundle.preprocessor.transform(work_df[raw_input_columns]), dtype=np.float32)
    raw_clean_scores = (
        bundle.estimator.predict_proba(X_clean)[:, 1]
        if hasattr(bundle.estimator, "predict_proba")
        else bundle.estimator.predict(X_clean).astype(float)
    )
    cal_p_arr = np.asarray(calibrator.predict_positive_proba(raw_clean_scores), dtype=float)
    clean_m = compute_binary_metrics(work_y, (cal_p_arr >= bundle.selected_threshold).astype(int), cal_p_arr)
    base_auc = clean_m["roc_auc"]
    base_bal = clean_m["balanced_accuracy"]

    results: list[dict[str, Any]] = [
        _evaluate_perturbed_raw(
            work_df.copy(),
            work_y,
            raw_input_columns,
            task_id,
            bundle,
            calibrator,
            ood_detector,
            entropy_threshold,
            base_auc,
            base_bal,
            perturbation_type="clean_baseline",
            severity="0%",
            is_synthetic=False,
        )
    ]

    # Identify true numeric vs categorical columns from schema when supplied
    if raw_numeric_cols is not None:
        num_cols = [c for c in raw_numeric_cols if c in raw_input_columns]
    else:
        num_cols = [
            c
            for c in raw_input_columns
            if pd.api.types.is_numeric_dtype(work_df[c])
            and not c.startswith("flag_")
            and c not in {"sex", "cp", "fbs", "restecg", "exang", "slope", "thal", "fbs_gt_120", "exertional_or_exercise_angina", "pericardial_effusion"}
        ]
    if raw_categorical_cols is not None:
        cat_cols = [c for c in raw_categorical_cols if c in raw_input_columns and not c.startswith("flag_")]
    else:
        cat_cols = [c for c in raw_input_columns if c not in num_cols and not c.startswith("flag_")]

    # 1. Increasing missing-value rates (MCAR masking across predictor cells)
    for rate in mode_cfg.get("missing_rates", [0.10, 0.20, 0.30]):
        noisy = work_df.copy()
        mask = rng.random(size=(len(noisy), len(raw_input_columns))) < float(rate)
        for j, col in enumerate(raw_input_columns):
            noisy.loc[mask[:, j], col] = np.nan
        results.append(
            _evaluate_perturbed_raw(
                noisy,
                work_y,
                raw_input_columns,
                task_id,
                bundle,
                calibrator,
                ood_detector,
                entropy_threshold,
                base_auc,
                base_bal,
                perturbation_type="missing_data_mcar",
                severity=f"{int(rate * 100)}%",
            )
        )

    # 2. Plausible numerical measurement noise (scaled by empirical column SD)
    for sigma in mode_cfg.get("noise_sigmas", [0.10, 0.25]):
        noisy = work_df.copy()
        for col in num_cols:
            vals = pd.to_numeric(noisy[col], errors="coerce")
            sd = float(vals.std(skipna=True)) if vals.notna().sum() > 1 else 0.0
            if sd > 0:
                delta = rng.normal(0.0, float(sigma) * sd, size=len(noisy))
                updated = vals + delta
                if col in {"age", "Age", "age_at_heart_attack", "trestbps", "BP", "chol", "thalach", "PR"}:
                    updated = np.clip(updated, 1.0, None)
                noisy[col] = updated
        results.append(
            _evaluate_perturbed_raw(
                noisy,
                work_y,
                raw_input_columns,
                task_id,
                bundle,
                calibrator,
                ood_detector,
                entropy_threshold,
                base_auc,
                base_bal,
                perturbation_type="measurement_noise_gaussian",
                severity=f"{sigma} SD",
            )
        )

    # 3. Unknown categorical perturbation
    if cat_cols:
        for cat_rate in mode_cfg.get("unknown_cat_rates", [0.15]):
            noisy = work_df.copy()
            for col in cat_cols:
                m = rng.random(size=len(noisy)) < float(cat_rate)
                if m.any():
                    noisy[col] = noisy[col].astype("object")
                    noisy.loc[m, col] = "UNSEEN_CATEGORY_STRESS"
            results.append(
                _evaluate_perturbed_raw(
                    noisy,
                    work_y,
                    raw_input_columns,
                    task_id,
                    bundle,
                    calibrator,
                    ood_detector,
                    entropy_threshold,
                    base_auc,
                    base_bal,
                    perturbation_type="unknown_categorical_values",
                    severity=f"{int(cat_rate * 100)}%",
                )
            )

    # 4. Synthetic covariate population shift (+15 years age or ECG signal quality noise flags)
    shift_df = work_df.copy()
    age_shift = float(mode_cfg.get("synthetic_age_shift_years", 15.0))
    shifted_label = None
    for age_col in ("age", "Age", "age_at_heart_attack"):
        if age_col in shift_df.columns:
            shift_df[age_col] = np.clip(pd.to_numeric(shift_df[age_col], errors="coerce") + age_shift, 18.0, 99.0)
            shifted_label = f"+{int(age_shift)}y age"
            break
    if shifted_label:
        results.append(
            _evaluate_perturbed_raw(
                shift_df,
                work_y,
                raw_input_columns,
                task_id,
                bundle,
                calibrator,
                ood_detector,
                entropy_threshold,
                base_auc,
                base_bal,
                perturbation_type="synthetic_covariate_age_shift",
                severity=shifted_label,
            )
        )

    if "ecg" in task_id.lower():
        ecg_noisy = work_df.copy()
        for fc in ("flag_baseline_drift", "flag_static_noise", "flag_burst_noise"):
            if fc in ecg_noisy.columns:
                ecg_noisy[fc] = 1
        results.append(
            _evaluate_perturbed_raw(
                ecg_noisy,
                work_y,
                raw_input_columns,
                task_id,
                bundle,
                calibrator,
                ood_detector,
                entropy_threshold,
                base_auc,
                base_bal,
                perturbation_type="ecg_signal_quality_degradation_flags",
                severity="3 noise flags active",
            )
        )

    return results
