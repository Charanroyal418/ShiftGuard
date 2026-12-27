"""Phase 3 tabular cardiac dataset preprocessing pipelines (leakage-free fit on train only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_processing.feature_engineering import UCITabularFeatureEngineer, ZAlizadehFeatureEngineer
from data_processing.pipeline_utils import (
    build_feature_signature,
    build_tabular_preprocessor,
    load_phase3_config,
    save_model_ready_bundle,
    split_train_val_test,
)
from data_processing.schemas import PROJECT_ROOT
from data_processing.splits import verify_no_group_overlap


UCI_BASE_NUMERIC = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "ca",
]
UCI_ENGINEERED_NUMERIC = [
    "pct_predicted_max_hr",
    "st_depression_hr_ratio",
    "rate_pressure_proxy",
]
UCI_CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

HARMONIZED_NUMERIC = ["age", "trestbps"]
HARMONIZED_CATEGORICAL = ["sex", "fbs_gt_120", "exertional_or_exercise_angina"]


def _verify_split_duplicate_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, int]:
    """Check whether exact feature rows leak across train/val/test partitions."""
    s_tr = set(build_feature_signature(train_df, feature_cols))
    s_va = set(build_feature_signature(val_df, feature_cols))
    s_te = set(build_feature_signature(test_df, feature_cols))
    return {
        "train_val_exact_overlap": len(s_tr.intersection(s_va)),
        "train_test_exact_overlap": len(s_tr.intersection(s_te)),
        "val_test_exact_overlap": len(s_va.intersection(s_te)),
    }


def _preprocess_uci_variant(
    df: pd.DataFrame,
    variant_key: str,
    cfg: dict[str, Any],
    root_dir: Path,
    stratify_by_site: bool = False,
) -> dict[str, Any]:
    splits_cfg = cfg["splits"]
    seed = int(cfg["random_seed"])
    work = df.dropna(subset=["target_cad"]).copy()
    raw_predictors = UCI_BASE_NUMERIC + UCI_CATEGORICAL

    # Group identical feature signatures so duplicate records never straddle splits.
    work["_feature_sig"] = build_feature_signature(work, raw_predictors)
    if stratify_by_site and "site" in work.columns:
        work["_strat_key"] = work["site"].astype(str) + "_" + work["target_cad"].astype(int).astype(str)
        strat_col = "_strat_key"
    else:
        strat_col = "target_cad"

    train_df, val_df, test_df = split_train_val_test(
        work,
        target_col="target_cad",
        group_col="_feature_sig",
        stratify_col=strat_col,
        train_ratio=splits_cfg["train_ratio"],
        val_ratio=splits_cfg["val_ratio"],
        test_ratio=splits_cfg["test_ratio"],
        random_state=seed,
    )
    verify_no_group_overlap(train_df["patient_uid"], val_df["patient_uid"])
    verify_no_group_overlap(train_df["patient_uid"], test_df["patient_uid"])
    verify_no_group_overlap(val_df["patient_uid"], test_df["patient_uid"])
    overlap_checks = _verify_split_duplicate_leakage(train_df, val_df, test_df, raw_predictors)

    pipeline = build_tabular_preprocessor(
        numeric_cols=UCI_BASE_NUMERIC + UCI_ENGINEERED_NUMERIC,
        categorical_cols=UCI_CATEGORICAL,
        feature_engineer=UCITabularFeatureEngineer(),
    )
    X_train_raw = train_df[raw_predictors]
    X_val_raw = val_df[raw_predictors]
    X_test_raw = test_df[raw_predictors]
    y_train = train_df["target_cad"].astype(int).to_numpy()
    y_val = val_df["target_cad"].astype(int).to_numpy()
    y_test = test_df["target_cad"].astype(int).to_numpy()

    # CRITICAL: fit strictly on training split only.
    pipeline.fit(X_train_raw, y_train)

    out_dir = root_dir / cfg["paths"]["model_ready_dir"] / variant_key
    split_meta = {
        "variant": variant_key,
        "random_seed": seed,
        "split_strategy": "duplicate_signature_grouped_stratified_70_15_15",
        "counts": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df)), "total": int(len(work))},
        "class_balance": {
            "train": {str(k): int(v) for k, v in pd.Series(y_train).value_counts().items()},
            "val": {str(k): int(v) for k, v in pd.Series(y_val).value_counts().items()},
            "test": {str(k): int(v) for k, v in pd.Series(y_test).value_counts().items()},
        },
        "leakage_checks": {
            "patient_uid_overlap": 0,
            **overlap_checks,
            "preprocessor_fitted_on": "train_only",
        },
    }
    if "site" in work.columns:
        split_meta["site_counts"] = {
            split_name: {str(k): int(v) for k, v in frame["site"].value_counts().items()}
            for split_name, frame in (("train", train_df), ("val", val_df), ("test", test_df))
        }

    bundle = save_model_ready_bundle(
        output_dir=out_dir,
        dataset_key=variant_key,
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_test_raw=X_test_raw,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        fitted_pipeline=pipeline,
        schema_info={
            "raw_input_columns": raw_predictors,
            "numeric_columns": UCI_BASE_NUMERIC + UCI_ENGINEERED_NUMERIC,
            "categorical_columns": UCI_CATEGORICAL,
            "excluded_from_features": ["site", "site_record_index", "patient_uid", "num", "target_cad", "chol_was_zero_flag", "trestbps_was_zero_flag", "is_exact_feature_duplicate"],
            "pii_or_ids_removed": True,
        },
        label_mapping={"0": "no_significant_angiographic_cad (<50% narrowing)", "1": "cad_present (num > 0)"},
        split_metadata=split_meta,
        config_snapshot=cfg,
    )
    bundle["leakage_checks"] = split_meta["leakage_checks"]
    bundle["class_balance"] = split_meta["class_balance"]
    return bundle


def _preprocess_z_alizadeh_standalone(
    z_df: pd.DataFrame,
    cfg: dict[str, Any],
    root_dir: Path,
) -> dict[str, Any]:
    """Preprocess standalone 55-feature Z-Alizadeh Sani cohort cleanly without leakage."""
    splits_cfg = cfg["splits"]
    seed = int(cfg["random_seed"])
    work = z_df.dropna(subset=["target_cad"]).copy()

    # Clean known categorical spelling & case inconsistencies (e.g. 'Fmale', 'mild' vs 'Mild').
    work["Sex"] = (
        work["Sex"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"fmale": "female"})
        .str.title()
    )
    for obj_col in work.select_dtypes(include=["object"]).columns:
        if obj_col not in {"cohort", "patient_uid", "Cath"}:
            non_null = work[obj_col].notna()
            cleaned_vals = work.loc[non_null, obj_col].astype(str).str.strip().str.lower()
            work.loc[non_null, obj_col] = cleaned_vals

    exclude = {"cohort", "patient_uid", "Cath", "target_cad"}
    raw_cols = [c for c in work.columns if c not in exclude]
    engineered_cols = [
        "atherogenic_ldl_hdl_ratio",
        "tg_hdl_ratio",
        "friedewald_non_hdl_chol",
        "neutrophil_lymphocyte_ratio",
        "resting_shock_index",
    ]
    numeric_base = [c for c in raw_cols if pd.api.types.is_numeric_dtype(work[c])]
    categorical_cols = [c for c in raw_cols if c not in numeric_base]

    work["_feature_sig"] = build_feature_signature(work, raw_cols)
    train_df, val_df, test_df = split_train_val_test(
        work,
        target_col="target_cad",
        group_col="_feature_sig",
        train_ratio=splits_cfg["train_ratio"],
        val_ratio=splits_cfg["val_ratio"],
        test_ratio=splits_cfg["test_ratio"],
        random_state=seed,
    )
    overlap_checks = _verify_split_duplicate_leakage(train_df, val_df, test_df, raw_cols)

    pipeline = build_tabular_preprocessor(
        numeric_cols=numeric_base + engineered_cols,
        categorical_cols=categorical_cols,
        feature_engineer=ZAlizadehFeatureEngineer(),
    )
    X_train_raw, X_val_raw, X_test_raw = train_df[raw_cols], val_df[raw_cols], test_df[raw_cols]
    y_train = train_df["target_cad"].astype(int).to_numpy()
    y_val = val_df["target_cad"].astype(int).to_numpy()
    y_test = test_df["target_cad"].astype(int).to_numpy()
    pipeline.fit(X_train_raw, y_train)

    out_dir = root_dir / cfg["paths"]["model_ready_dir"] / "z_alizadeh_sani_standalone"
    split_meta = {
        "variant": "z_alizadeh_sani_standalone",
        "random_seed": seed,
        "split_strategy": "stratified_70_15_15",
        "counts": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df)), "total": int(len(work))},
        "class_balance": {
            "train": {str(k): int(v) for k, v in pd.Series(y_train).value_counts().items()},
            "val": {str(k): int(v) for k, v in pd.Series(y_val).value_counts().items()},
            "test": {str(k): int(v) for k, v in pd.Series(y_test).value_counts().items()},
        },
        "leakage_checks": {"patient_uid_overlap": 0, **overlap_checks, "preprocessor_fitted_on": "train_only"},
    }
    bundle = save_model_ready_bundle(
        output_dir=out_dir,
        dataset_key="z_alizadeh_sani_standalone",
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_test_raw=X_test_raw,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        fitted_pipeline=pipeline,
        schema_info={
            "raw_input_columns": raw_cols,
            "numeric_columns": numeric_base + engineered_cols,
            "categorical_columns": categorical_cols,
            "excluded_from_features": ["cohort", "patient_uid", "Cath", "target_cad"],
            "pii_or_ids_removed": True,
        },
        label_mapping={"0": "Normal (<50% stenosis)", "1": "Cad (>=50% stenosis)"},
        split_metadata=split_meta,
        config_snapshot=cfg,
    )
    bundle["leakage_checks"] = split_meta["leakage_checks"]
    bundle["class_balance"] = split_meta["class_balance"]
    return bundle


def _preprocess_uci_harmonized_external(
    uci_df: pd.DataFrame,
    z_harmonized_df: pd.DataFrame,
    cfg: dict[str, Any],
    root_dir: Path,
) -> dict[str, Any]:
    """Fit harmonized preprocessor ONLY on UCI Heart Disease train split; apply untouched to Z-Alizadeh external cohort."""
    splits_cfg = cfg["splits"]
    seed = int(cfg["random_seed"])

    uci_clean = uci_df.dropna(subset=["target_cad"]).copy()
    uci_harm = pd.DataFrame(
        {
            "patient_uid": uci_clean["patient_uid"],
            "site": uci_clean["site"],
            "age": pd.to_numeric(uci_clean["age"], errors="coerce"),
            "trestbps": pd.to_numeric(uci_clean["trestbps"], errors="coerce"),
            "sex": uci_clean["sex"],
            "fbs_gt_120": uci_clean["fbs"],
            "exertional_or_exercise_angina": uci_clean["exang"],
            "target_cad": uci_clean["target_cad"].astype(int),
        }
    )
    harm_cols = HARMONIZED_NUMERIC + HARMONIZED_CATEGORICAL
    uci_harm["_feature_sig"] = build_feature_signature(uci_harm, harm_cols)
    uci_harm["_strat"] = uci_harm["site"].astype(str) + "_" + uci_harm["target_cad"].astype(str)

    train_df, val_df, test_df = split_train_val_test(
        uci_harm,
        target_col="target_cad",
        group_col="_feature_sig",
        stratify_col="_strat",
        train_ratio=splits_cfg["train_ratio"],
        val_ratio=splits_cfg["val_ratio"],
        test_ratio=splits_cfg["test_ratio"],
        random_state=seed,
    )

    pipeline = build_tabular_preprocessor(
        numeric_cols=HARMONIZED_NUMERIC,
        categorical_cols=HARMONIZED_CATEGORICAL,
        feature_engineer=None,
    )
    y_train = train_df["target_cad"].to_numpy()
    pipeline.fit(train_df[harm_cols], y_train)

    bundle = save_model_ready_bundle(
        output_dir=root_dir / cfg["paths"]["model_ready_dir"] / "uci_harmonized_cross_cohort",
        dataset_key="uci_harmonized_cross_cohort",
        X_train_raw=train_df[harm_cols],
        X_val_raw=val_df[harm_cols],
        X_test_raw=test_df[harm_cols],
        y_train=y_train,
        y_val=val_df["target_cad"].to_numpy(),
        y_test=test_df["target_cad"].to_numpy(),
        fitted_pipeline=pipeline,
        schema_info={
            "harmonized_columns": harm_cols,
            "note": "Fitted on UCI train split only; external Z-Alizadeh transformed out-of-sample without refitting.",
        },
        label_mapping={"0": "no_cad", "1": "cad_present"},
        split_metadata={
            "counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
            "external_test_count": int(len(z_harmonized_df)),
        },
        config_snapshot=cfg,
    )

    z_clean = z_harmonized_df.dropna(subset=["target_cad"]).copy()
    z_aligned = pd.DataFrame(
        {
            "age": pd.to_numeric(z_clean["age"], errors="coerce").astype("float64"),
            "trestbps": pd.to_numeric(z_clean["trestbps"], errors="coerce").astype("float64"),
            "sex": pd.to_numeric(z_clean["sex"], errors="coerce").astype("float64"),
            "fbs_gt_120": pd.to_numeric(z_clean["fbs_gt_120"], errors="coerce").astype("float64"),
            "exertional_or_exercise_angina": pd.to_numeric(z_clean["exertional_chest_pain"], errors="coerce").astype("float64"),
        }
    )
    X_ext_t = np.asarray(pipeline.transform(z_aligned[harm_cols]), dtype=np.float32)
    y_ext = z_clean["target_cad"].astype(int).to_numpy()
    out_dir = Path(bundle["output_dir"])
    np.save(out_dir / "X_external_z_alizadeh.npy", X_ext_t)
    np.save(out_dir / "y_external_z_alizadeh.npy", y_ext)
    pd.DataFrame(X_ext_t, columns=bundle["feature_names"]).assign(target=y_ext).to_csv(
        out_dir / "external_z_alizadeh_transformed.csv",
        index=False,
    )
    bundle["external_shape"] = list(X_ext_t.shape)
    return bundle


def run_tabular_preprocessing(
    config: dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute all configured Phase 3 tabular preprocessing workflows."""
    root = root_dir or PROJECT_ROOT
    cfg = config or load_phase3_config(root / "configs" / "phase3_preprocessing.json")
    t_cfg = cfg["tabular"]
    results: dict[str, Any] = {}

    uci_path = root / t_cfg["uci_cleveland_csv"]
    if uci_path.exists():
        uci_df = pd.read_csv(uci_path)
        if t_cfg.get("uci_cleveland_enabled", True):
            cleveland_df = uci_df[uci_df["site"] == "cleveland"].copy()
            results["uci_heart_cleveland"] = _preprocess_uci_variant(
                cleveland_df, "uci_heart_cleveland", cfg, root, stratify_by_site=False
            )
        if t_cfg.get("uci_multisite_enabled", True):
            results["uci_heart_multisite"] = _preprocess_uci_variant(
                uci_df, "uci_heart_multisite", cfg, root, stratify_by_site=True
            )
            # Save Leave-One-Site-Out fold assignment metadata for Phase 4 distribution-shift evaluation.
            loso_meta = {
                site: {
                    "train_rows": int((uci_df["site"] != site).sum()),
                    "test_rows": int((uci_df["site"] == site).sum()),
                }
                for site in sorted(uci_df["site"].unique())
            }
            (root / cfg["paths"]["model_ready_dir"] / "uci_loso_fold_plan.json").write_text(
                json.dumps(loso_meta, indent=2), encoding="utf-8"
            )

    z_path = root / t_cfg["z_alizadeh_csv"]
    if z_path.exists() and t_cfg.get("z_alizadeh_sani_enabled", True):
        z_df = pd.read_csv(z_path)
        results["z_alizadeh_sani_standalone"] = _preprocess_z_alizadeh_standalone(z_df, cfg, root)

    z_harm_path = root / cfg["paths"]["processed_dir"] / "external_z_alizadeh_sani_harmonized.csv"
    if uci_path.exists() and z_harm_path.exists() and t_cfg.get("uci_z_alizadeh_harmonized_external_enabled", True):
        uci_df = pd.read_csv(uci_path)
        z_harm_df = pd.read_csv(z_harm_path)
        results["uci_harmonized_cross_cohort"] = _preprocess_uci_harmonized_external(uci_df, z_harm_df, cfg, root)

    return results
