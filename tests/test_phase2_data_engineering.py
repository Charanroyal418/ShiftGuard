"""Tests for Phase 2 data cleaning, feature engineering, overlap detection, and zero-leakage preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_processing.phase2_catalog import export_phase2_catalog
from data_processing.phase2_pipeline import (
    EchoPhase2FeatureEngineer,
    PTBXLPhase2FeatureEngineer,
    TrainOnlyPercentileClipper,
    UCIPhase2FeatureEngineer,
    ZAlizadehPhase2FeatureEngineer,
    audit_statlog_cleveland_overlap,
    build_phase2_preprocessor,
    process_heart_failure_external,
    process_uci_v2,
)


def test_phase2_catalog_contains_primary_supplementary_overlap_and_restricted() -> None:
    cat = export_phase2_catalog()
    roles = {c["role"] for c in cat}
    assert {"existing_primary", "supplementary_open", "overlap_audit_only", "ami_vs_panic_research", "restricted_manual"} <= roles
    ids = {c["dataset_id"] for c in cat}
    assert "uci_heart_failure_clinical_records" in ids
    assert "uci_statlog_heart_overlap_audit" in ids
    assert "mimic_iv_ed_demo" in ids


def test_train_only_clipper_and_unscaled_binary_missing_indicators() -> None:
    rng = np.random.default_rng(42)
    X_tr = pd.DataFrame(
        {
            "age": rng.integers(35, 75, size=30).astype(float),
            "chol": np.concatenate([[np.nan, np.nan], rng.uniform(160, 280, size=28)]),
            "sex": rng.integers(0, 2, size=30).astype(float),
        }
    )
    X_te = pd.DataFrame({"age": [55.0, 60.0], "chol": [np.nan, 9999.0], "sex": [1.0, 0.0]})

    clipper = TrainOnlyPercentileClipper(0.05, 0.95).fit(X_tr[["age", "chol"]])
    clipped_te = clipper.transform(X_te[["age", "chol"]])
    assert clipped_te[1, 1] <= clipper.upper_bounds_[1]

    pipe = build_phase2_preprocessor(["age", "chol"], ["sex"], use_winsorization=True, add_missing_indicators=True)
    pipe.fit(X_tr)
    X_tr_mat = pipe.transform(X_tr)
    # Column 2 is the binary MissingIndicator for chol (must stay exact 0.0 or 1.0, unscaled)
    missing_col = X_tr_mat[:, 2]
    assert set(np.unique(missing_col)).issubset({0.0, 1.0})


def test_phase2_feature_engineers_compute_expected_clinical_values() -> None:
    uci = pd.DataFrame({"age": [60.0], "trestbps": [150.0], "thalach": [130.0], "oldpeak": [2.0], "exang": [1.0]})
    uci_out = UCIPhase2FeatureEngineer().transform(uci)
    assert np.isclose(uci_out.loc[0, "chronotropic_reserve_deficit"], 30.0)
    assert np.isclose(uci_out.loc[0, "age_trestbps_load"], 90.0)
    assert np.isclose(uci_out.loc[0, "ischemic_burden_proxy"], 4.0)
    assert uci_out.loc[0, "hypertensive_bp_flag"] == 1.0

    zas = pd.DataFrame(
        {
            "LDL": [120.0],
            "HDL": [40.0],
            "TG": [150.0],
            "Neut": [60.0],
            "Lymph": [30.0],
            "BP": [145.0],
            "PR": [80.0],
            "Weight": [70.0],
            "Length": [175.0],
            "Q Wave": [1.0],
            "St Elevation": [0.0],
            "St Depression": [1.0],
            "Tinversion": [1.0],
        }
    )
    zas_out = ZAlizadehPhase2FeatureEngineer().transform(zas)
    assert np.isclose(zas_out.loc[0, "rate_pressure_product"], 11600.0)
    assert np.isclose(zas_out.loc[0, "ischemic_ecg_sign_count"], 3.0)
    assert np.isclose(zas_out.loc[0, "bmi_derived_check"], 70.0 / (1.75**2))

    ptb = pd.DataFrame(
        {
            "PR_Int_Global": [180.0],
            "QRS_Dur_Global": [90.0],
            "QRS_AxisFront_Global": [30.0],
            "T_AxisFront_Global": [60.0],
            "ST_Amp80ms_I": [0.15],
            "ST_Amp80ms_V2": [-0.10],
        }
    )
    ptb_out = PTBXLPhase2FeatureEngineer().transform(ptb)
    assert np.isclose(ptb_out.loc[0, "pr_to_qrs_ratio"], 2.0)
    assert ptb_out.loc[0, "st80_elevated_lead_count"] == 1
    assert ptb_out.loc[0, "st80_depressed_lead_count"] == 1

    echo = pd.DataFrame({"fractional_shortening": [0.3], "wall_motion_index": [1.5], "lvdd": [5.0], "age_at_heart_attack": [64.0]})
    echo_out = EchoPhase2FeatureEngineer().transform(echo)
    assert np.isclose(echo_out.loc[0, "contractile_reserve_ratio"], 0.2)
    assert np.isclose(echo_out.loc[0, "ventricular_dilation_severity"], 7.5)


def test_uci_v2_cleans_negative_oldpeak_removes_duplicates_and_prevents_leakage(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 36
    df = pd.DataFrame(
        {
            "site": ["cleveland"] * 18 + ["switzerland"] * 18,
            "age": rng.integers(40, 75, size=n).astype(float),
            "sex": rng.integers(0, 2, size=n).astype(float),
            "cp": rng.integers(1, 5, size=n).astype(float),
            "trestbps": rng.integers(100, 170, size=n).astype(float),
            "chol": rng.integers(150, 300, size=n).astype(float),
            "fbs": rng.integers(0, 2, size=n).astype(float),
            "restecg": rng.integers(0, 3, size=n).astype(float),
            "thalach": rng.integers(100, 180, size=n).astype(float),
            "exang": rng.integers(0, 2, size=n).astype(float),
            "oldpeak": np.concatenate([[-1.5, -0.5], np.round(rng.uniform(0.0, 3.5, size=n - 2), 1)]),
            "slope": rng.integers(1, 4, size=n).astype(float),
            "ca": rng.integers(0, 4, size=n).astype(float),
            "thal": rng.choice([3.0, 6.0, 7.0], size=n),
            "patient_uid": [f"p_{i:03d}" for i in range(n)],
            "chol_was_zero_flag": [False] * n,
            "trestbps_was_zero_flag": [False] * n,
            "target_cad": np.tile([0, 1], n // 2),
        }
    )
    # Inject exact feature duplicate row
    pred_cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
    df.loc[20, pred_cols] = df.loc[19, pred_cols]

    cleaned_csv = tmp_path / "uci_heart_disease_cleaned.csv"
    df.to_csv(cleaned_csv, index=False)

    res = process_uci_v2(cleaned_csv, tmp_path / "v2")
    assert res["uci_heart_multisite_v2"]["quality_improvements"]["negative_oldpeak_cleaned"] == 2
    assert res["uci_heart_multisite_v2"]["quality_improvements"]["duplicates_removed"] == 1
    assert res["uci_heart_multisite_v2"]["leakage_checks"]["train_test_exact_overlap"] == 0
    assert res["uci_harmonized_cross_cohort_v2"]["quality_improvements"]["excluded_mismatched_exang"] is True


def test_statlog_overlap_detector_and_heart_failure_external_guard(tmp_path: Path) -> None:
    cl_csv = tmp_path / "uci_cleaned.csv"
    pd.DataFrame(
        [
            {"site": "cleveland", "age": 63.0, "sex": 1.0, "cp": 1.0, "trestbps": 145.0, "chol": 233.0, "fbs": 1.0, "restecg": 2.0, "thalach": 150.0, "exang": 0.0, "oldpeak": 2.3, "slope": 3.0, "ca": 0.0, "thal": 6.0},
            {"site": "cleveland", "age": 67.0, "sex": 1.0, "cp": 4.0, "trestbps": 160.0, "chol": 286.0, "fbs": 0.0, "restecg": 2.0, "thalach": 108.0, "exang": 1.0, "oldpeak": 1.5, "slope": 2.0, "ca": 3.0, "thal": 3.0},
        ]
    ).to_csv(cl_csv, index=False)

    st_dir = tmp_path / "statlog"
    st_dir.mkdir()
    (st_dir / "heart.dat").write_text(
        "63.0 1.0 1.0 145.0 233.0 1.0 2.0 150.0 0.0 2.3 3.0 0.0 6.0 1\n",
        encoding="utf-8",
    )
    audit = audit_statlog_cleveland_overlap(cl_csv, st_dir)
    assert audit["exact_13_feature_overlap_rows"] == 1
    assert audit["merge_decision"] == "REJECT_POOLING_DUPLICATE_COHORT"

    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    pd.DataFrame(
        [{"age": 75.0, "ejection_fraction": 20, "serum_creatinine": 1.9, "time": 4, "DEATH_EVENT": 1}]
    ).to_csv(hf_dir / "heart_failure.csv", index=False)
    hf_out = process_heart_failure_external(hf_dir, tmp_path / "ext")
    assert hf_out["rows"] == 1
    assert hf_out["poolable_with_uci_echo"] is False
