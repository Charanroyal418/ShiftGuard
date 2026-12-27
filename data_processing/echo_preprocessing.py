"""Phase 3 ECHO preprocessing pipeline (UCI Echocardiogram baseline + EchoNet-Dynamic deferral status)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from data_processing.pipeline_utils import (
    build_tabular_preprocessor,
    load_phase3_config,
    save_model_ready_bundle,
    split_train_val_test,
)
from data_processing.schemas import PROJECT_ROOT
from data_processing.splits import verify_no_group_overlap


UCI_ECHO_NUMERIC = [
    "age_at_heart_attack",
    "fractional_shortening",
    "epss",
    "lvdd",
    "wall_motion_score",
    "wall_motion_index",
]
UCI_ECHO_CATEGORICAL = ["pericardial_effusion"]
UCI_ECHO_LEAKY_OR_ID_COLS = ["echo_record_id", "survival_months", "still_alive", "mult", "group", "alive_at_1"]


def run_echo_preprocessing(
    config: dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Process baseline UCI Echocardiogram rows without leakage and report deferred EchoNet-Dynamic status."""
    root = root_dir or PROJECT_ROOT
    cfg = config or load_phase3_config(root / "configs" / "phase3_preprocessing.json")
    echo_cfg = cfg["echo"]

    echonet_status = {
        "enabled": bool(echo_cfg.get("echonet_dynamic_enabled", False)),
        "status": "deferred_pending_dua",
        "reason": echo_cfg.get("echonet_blocked_reason", "Stanford DUA approval required."),
    }

    if not echo_cfg.get("uci_echo_baseline_enabled", True):
        return {"uci_echocardiogram": {"status": "disabled"}, "echonet_dynamic": echonet_status}

    csv_path = root / echo_cfg["uci_echo_csv"]
    if not csv_path.exists():
        return {"uci_echocardiogram": {"status": "skipped_missing_file"}, "echonet_dynamic": echonet_status}

    raw_df = pd.read_csv(csv_path)
    total_valid_rows = int(len(raw_df))
    work = raw_df.dropna(subset=["alive_at_1"]).copy()
    excluded_missing_target = int(total_valid_rows - len(work))
    work["target_alive_at_1"] = work["alive_at_1"].astype(int)

    splits_cfg = cfg["splits"]
    seed = int(cfg["random_seed"])
    train_df, val_df, test_df = split_train_val_test(
        work,
        target_col="target_alive_at_1",
        group_col="echo_record_id",
        train_ratio=splits_cfg["train_ratio"],
        val_ratio=splits_cfg["val_ratio"],
        test_ratio=splits_cfg["test_ratio"],
        random_state=seed,
    )
    verify_no_group_overlap(train_df["echo_record_id"], val_df["echo_record_id"])
    verify_no_group_overlap(train_df["echo_record_id"], test_df["echo_record_id"])
    verify_no_group_overlap(val_df["echo_record_id"], test_df["echo_record_id"])

    predictors = UCI_ECHO_NUMERIC + UCI_ECHO_CATEGORICAL
    pipeline = build_tabular_preprocessor(
        numeric_cols=UCI_ECHO_NUMERIC,
        categorical_cols=UCI_ECHO_CATEGORICAL,
        feature_engineer=None,
    )
    y_train = train_df["target_alive_at_1"].to_numpy()
    y_val = val_df["target_alive_at_1"].to_numpy()
    y_test = test_df["target_alive_at_1"].to_numpy()

    pipeline.fit(train_df[predictors], y_train)

    out_dir = root / cfg["paths"]["model_ready_dir"] / "uci_echocardiogram_baseline"
    split_meta = {
        "variant": "uci_echocardiogram_baseline",
        "random_seed": seed,
        "split_strategy": "stratified_70_15_15",
        "raw_valid_rows_after_line50_quarantine": total_valid_rows,
        "excluded_missing_target_alive_at_1": excluded_missing_target,
        "counts": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df)), "total_labeled": int(len(work))},
        "class_balance": {
            "train": {str(k): int(v) for k, v in pd.Series(y_train).value_counts().items()},
            "val": {str(k): int(v) for k, v in pd.Series(y_val).value_counts().items()},
            "test": {str(k): int(v) for k, v in pd.Series(y_test).value_counts().items()},
        },
        "leakage_checks": {
            "echo_record_id_overlap": 0,
            "excluded_leaky_or_admin_columns": UCI_ECHO_LEAKY_OR_ID_COLS,
            "preprocessor_fitted_on": "train_only",
        },
        "limitations": [
            "Very small labeled sample size (n=74); exploratory baseline only.",
            "Lacks modern echocardiographic LVEF%, chamber volumes, and valve Doppler metrics (EchoNet-Dynamic deferred pending Stanford DUA).",
        ],
    }

    bundle = save_model_ready_bundle(
        output_dir=out_dir,
        dataset_key="uci_echocardiogram_baseline",
        X_train_raw=train_df[predictors],
        X_val_raw=val_df[predictors],
        X_test_raw=test_df[predictors],
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        fitted_pipeline=pipeline,
        schema_info={
            "raw_input_columns": predictors,
            "numeric_columns": UCI_ECHO_NUMERIC,
            "categorical_columns": UCI_ECHO_CATEGORICAL,
            "excluded_leaky_or_admin_columns": UCI_ECHO_LEAKY_OR_ID_COLS,
            "pii_or_ids_removed": True,
        },
        label_mapping={"0": "did_not_survive_1_year_post_mi", "1": "alive_at_1_year_post_mi"},
        split_metadata=split_meta,
        config_snapshot=cfg,
    )
    bundle["leakage_checks"] = split_meta["leakage_checks"]
    bundle["class_balance"] = split_meta["class_balance"]
    bundle["excluded_missing_target"] = excluded_missing_target
    return {"uci_echocardiogram_baseline": bundle, "echonet_dynamic": echonet_status}
