"""Phase 3 ECG preprocessing pipeline (PTB-XL v1.0.3 + PTB-XL+ v1.0.1 Uni-G structured features)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_processing.feature_engineering import PTBXLFeatureEngineer
from data_processing.pipeline_utils import (
    build_tabular_preprocessor,
    load_phase3_config,
    save_model_ready_bundle,
)
from data_processing.schemas import PROJECT_ROOT
from data_processing.splits import verify_no_group_overlap


GLOBAL_ECG_CANDIDATES: tuple[str, ...] = (
    "HR__Global",
    "HR_Sinus_Global",
    "HR_Ventr_Global",
    "RR_Mean_Global",
    "RR_StdDev_Global",
    "HR_Var_Global",
    "P_Dur_Global",
    "PR_Int_Global",
    "QRS_Dur_Global",
    "ST_Dur_Global",
    "QT_Int_Global",
    "QT_Disp_Global",
    "QT_IntCorr_Global",
    "QT_IntBazett_Global",
    "QT_IntFridericia_Global",
    "QT_IntFramingham_Global",
    "T_Dur_Global",
    "P_AxisFront_Global",
    "QRS_AxisFront_Global",
    "ST_AxisFront_Global",
    "T_AxisFront_Global",
    "P_Term_V1",
    "LVH_Strain_Global",
)

LEADS_12: tuple[str, ...] = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
LEAD_FAMILIES: tuple[str, ...] = ("QRS_Dur", "QT_Int", "ST_Amp", "ST_Amp80ms", "T_Amp", "R_Amp", "S_Amp", "Q_Amp", "P_Amp", "ST_Slope")


def _flag_unphysiological_ecg_intervals(df: pd.DataFrame) -> dict[str, int]:
    """Count physiological edge anomalies in Uni-G automated measurements without deleting patients."""
    flags: dict[str, int] = {}
    checks = {
        "hr_out_of_bounds_20_250_bpm": ("HR__Global", 20.0, 250.0),
        "pr_out_of_bounds_50_500_ms": ("PR_Int_Global", 50.0, 500.0),
        "qrs_out_of_bounds_30_300_ms": ("QRS_Dur_Global", 30.0, 300.0),
        "qtc_bazett_gt_700_ms": ("QT_IntBazett_Global", 200.0, 700.0),
    }
    for key, (col, lo, hi) in checks.items():
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            flags[key] = int((vals.notna() & ((vals < lo) | (vals > hi))).sum())
    return flags


def run_ecg_preprocessing(
    config: dict[str, Any] | None = None,
    root_dir: Path | None = None,
    max_rows_override: int | None = None,
) -> dict[str, Any]:
    """Run patient-disjoint Phase 3 preprocessing on PTB-XL + PTB-XL+ structured ECG features."""
    root = root_dir or PROJECT_ROOT
    cfg = config or load_phase3_config(root / "configs" / "phase3_preprocessing.json")
    ecg_cfg = cfg["ecg"]

    if not ecg_cfg.get("ptbxl_enabled", True):
        return {"status": "disabled_in_config"}

    meta_path = root / ecg_cfg["ptbxl_metadata_csv"]
    unig_path = root / ecg_cfg["ptbxl_unig_features_csv"]
    if not meta_path.exists() or not unig_path.exists():
        return {"status": "skipped_missing_raw_or_metadata", "meta_exists": meta_path.exists(), "unig_exists": unig_path.exists()}

    # Inspect candidate feature list in unig_features.csv header before loading.
    header_cols = list(pd.read_csv(unig_path, nrows=0).columns)
    lead_cols = [f"{fam}_{lead}" for fam in LEAD_FAMILIES for lead in LEADS_12 if f"{fam}_{lead}" in header_cols]
    global_cols = [c for c in GLOBAL_ECG_CANDIDATES if c in header_cols]
    selected_unig_cols = ["ecg_id"] + global_cols + lead_cols

    meta_df = pd.read_csv(meta_path)
    unig_df = pd.read_csv(unig_path, usecols=selected_unig_cols, nrows=max_rows_override)

    raw_meta_count = int(len(meta_df))
    raw_unig_count = int(len(unig_df))

    # Inner-join on ecg_id; records lacking Uni-G feature extraction are explicitly counted.
    merged = meta_df.merge(unig_df, on="ecg_id", how="inner")
    excluded_no_unig = int(raw_meta_count - len(merged)) if max_rows_override is None else 0

    # Derive deterministic row-wise signal quality indicator flags from PTB-XL annotations.
    merged["flag_baseline_drift"] = merged["baseline_drift"].notna().astype(int)
    merged["flag_static_noise"] = merged["static_noise"].notna().astype(int)
    merged["flag_burst_noise"] = merged["burst_noise"].notna().astype(int)
    merged["flag_electrodes_problems"] = merged["electrodes_problems"].notna().astype(int)
    merged["flag_pacemaker"] = merged["pacemaker"].notna().astype(int)

    # Target: ECG abnormality indicator (NORM == 0 means abnormal ECG statement vs NORM == 1).
    merged["target_ecg_abnormal"] = (merged["ecg_superclass_norm"] == 0).astype(int)

    interval_flags = _flag_unphysiological_ecg_intervals(merged)

    # Official PhysioNet patient-disjoint folds (1-8 train, 9 val, 10 test).
    train_folds = set(cfg["splits"]["ptbxl_train_folds"])
    val_folds = set(cfg["splits"]["ptbxl_val_folds"])
    test_folds = set(cfg["splits"]["ptbxl_test_folds"])

    train_df = merged[merged["strat_fold"].isin(train_folds)].copy()
    val_df = merged[merged["strat_fold"].isin(val_folds)].copy()
    test_df = merged[merged["strat_fold"].isin(test_folds)].copy()

    verify_no_group_overlap(train_df["patient_id"], val_df["patient_id"])
    verify_no_group_overlap(train_df["patient_id"], test_df["patient_id"])
    verify_no_group_overlap(val_df["patient_id"], test_df["patient_id"])
    verify_no_group_overlap(train_df["ecg_id"], val_df["ecg_id"])
    verify_no_group_overlap(train_df["ecg_id"], test_df["ecg_id"])

    # Select numeric/categorical inputs and drop >50% missing columns using TRAIN split statistics ONLY.
    miss_thresh = float(ecg_cfg.get("missing_column_drop_threshold", 0.50))
    candidate_numeric = ["age", "height", "weight"] + global_cols + lead_cols
    candidate_numeric = [c for c in candidate_numeric if c in train_df.columns]
    train_miss_rates = train_df[candidate_numeric].isna().mean()
    dropped_high_missing = sorted(train_miss_rates[train_miss_rates > miss_thresh].index.tolist())
    kept_numeric = [c for c in candidate_numeric if c not in dropped_high_missing]

    engineered_cols = [
        c
        for c in (
            "frontal_qrs_t_angle_deg",
            "st80_max_abs_mv",
            "st80_max_elevation_mv",
            "st80_min_depression_mv",
            "sokolow_lyon_lvh_mv",
            "cornell_lvh_mv",
            "precordial_r_progression_diff",
            "t_inversion_lead_count",
            "pathological_q_min_mv",
            "qtc_method_spread_ms",
        )
        if not (c == "frontal_qrs_t_angle_deg" and not {"QRS_AxisFront_Global", "T_AxisFront_Global"}.issubset(merged.columns))
    ]
    # Keep only engineered columns actually produced on train
    sample_eng = PTBXLFeatureEngineer().transform(train_df.head(5))
    engineered_cols = [c for c in engineered_cols if c in sample_eng.columns]
    categorical_cols = [
        "sex",
        "flag_baseline_drift",
        "flag_static_noise",
        "flag_burst_noise",
        "flag_electrodes_problems",
        "flag_pacemaker",
    ]
    raw_input_cols = list(dict.fromkeys(kept_numeric + ["QRS_AxisFront_Global", "T_AxisFront_Global"] + [f"ST_Amp80ms_{l}" for l in LEADS_12 if f"ST_Amp80ms_{l}" in merged.columns] + categorical_cols))
    raw_input_cols = [c for c in raw_input_cols if c in merged.columns]

    pipeline = build_tabular_preprocessor(
        numeric_cols=kept_numeric + engineered_cols,
        categorical_cols=categorical_cols,
        feature_engineer=PTBXLFeatureEngineer(),
    )
    y_train = train_df["target_ecg_abnormal"].to_numpy()
    y_val = val_df["target_ecg_abnormal"].to_numpy()
    y_test = test_df["target_ecg_abnormal"].to_numpy()

    pipeline.fit(train_df[raw_input_cols], y_train)

    out_dir = root / cfg["paths"]["model_ready_dir"] / "ptbxl_ecg_structured"
    split_meta = {
        "variant": "ptbxl_ecg_structured",
        "split_strategy": "physionet_official_strat_fold_patient_disjoint (1-8 train / 9 val / 10 test)",
        "raw_metadata_records": raw_meta_count,
        "unig_feature_records": raw_unig_count,
        "excluded_missing_unig_features": excluded_no_unig,
        "counts": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df)), "total_matched": int(len(merged))},
        "unique_patients": {
            "train": int(train_df["patient_id"].nunique()),
            "val": int(val_df["patient_id"].nunique()),
            "test": int(test_df["patient_id"].nunique()),
        },
        "class_balance": {
            "train": {str(k): int(v) for k, v in pd.Series(y_train).value_counts().items()},
            "val": {str(k): int(v) for k, v in pd.Series(y_val).value_counts().items()},
            "test": {str(k): int(v) for k, v in pd.Series(y_test).value_counts().items()},
        },
        "leakage_checks": {
            "patient_id_overlap": 0,
            "ecg_id_overlap": 0,
            "missingness_threshold_fitted_on": "train_only",
            "dropped_high_missing_cols_in_train": dropped_high_missing,
            "preprocessor_fitted_on": "train_only",
        },
        "signal_quality_and_interval_flags": interval_flags,
        "wfdb_waveforms_present": bool(ecg_cfg.get("wfdb_waveforms_present", False)),
        "wfdb_note": "Structured cardiologist-validated PTB-XL + Uni-G intervals/amplitudes used; 1.7 GB raw WFDB signals intentionally deferred.",
    }

    bundle = save_model_ready_bundle(
        output_dir=out_dir,
        dataset_key="ptbxl_ecg_structured",
        X_train_raw=train_df[raw_input_cols],
        X_val_raw=val_df[raw_input_cols],
        X_test_raw=test_df[raw_input_cols],
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        fitted_pipeline=pipeline,
        schema_info={
            "raw_input_columns": raw_input_cols,
            "numeric_columns": kept_numeric + engineered_cols,
            "categorical_columns": categorical_cols,
            "dropped_gt_50pct_missing_train": dropped_high_missing,
            "excluded_pii_or_identifiers": ["ecg_id", "patient_id", "recording_date", "report", "nurse", "site", "device", "filename_lr", "filename_hr"],
            "pii_or_ids_removed": True,
        },
        label_mapping={
            "0": "NORM (normal resting ECG statement)",
            "1": "ABNORMAL_ECG (MI, STTC, CD, HYP, or non-NORM diagnostic class)",
        },
        split_metadata=split_meta,
        config_snapshot=cfg,
    )

    # Also store auxiliary ECG MI-statement label arrays (separate from clinical AMI!).
    for split_name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        np.save(out_dir / f"y_mi_statement_{split_name}.npy", frame["ecg_superclass_mi"].astype(int).to_numpy())

    bundle["leakage_checks"] = split_meta["leakage_checks"]
    bundle["class_balance"] = split_meta["class_balance"]
    bundle["unique_patients"] = split_meta["unique_patients"]
    bundle["dropped_high_missing_cols_in_train"] = dropped_high_missing
    bundle["signal_quality_and_interval_flags"] = interval_flags
    bundle["excluded_missing_unig_features"] = excluded_no_unig
    return bundle
