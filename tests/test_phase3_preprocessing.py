"""Phase 3 tests for preprocessing pipelines, zero data leakage, reproducibility, and saved artifacts."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data_processing.ecg_preprocessing import _flag_unphysiological_ecg_intervals, run_ecg_preprocessing
from data_processing.echo_preprocessing import UCI_ECHO_LEAKY_OR_ID_COLS, run_echo_preprocessing
from data_processing.feature_engineering import PTBXLFeatureEngineer, UCITabularFeatureEngineer, ZAlizadehFeatureEngineer
from data_processing.pipeline_utils import build_tabular_preprocessor, load_phase3_config
from data_processing.tabular_preprocessing import run_tabular_preprocessing
from scripts.validate_processed_datasets import validate_all_processed


def _make_uci_sample_df(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "site": ["cleveland"] * n,
            "site_record_index": np.arange(1, n + 1),
            "age": rng.integers(35, 75, size=n).astype(float),
            "sex": rng.integers(0, 2, size=n).astype(float),
            "cp": rng.integers(1, 5, size=n).astype(float),
            "trestbps": rng.integers(100, 180, size=n).astype(float),
            "chol": rng.integers(150, 320, size=n).astype(float),
            "fbs": rng.integers(0, 2, size=n).astype(float),
            "restecg": rng.integers(0, 3, size=n).astype(float),
            "thalach": rng.integers(95, 190, size=n).astype(float),
            "exang": rng.integers(0, 2, size=n).astype(float),
            "oldpeak": np.round(rng.uniform(0.0, 4.0, size=n), 1),
            "slope": rng.integers(1, 4, size=n).astype(float),
            "ca": rng.integers(0, 4, size=n).astype(float),
            "thal": rng.choice([3.0, 6.0, 7.0], size=n),
            "num": np.tile([0, 1], n // 2),
            "patient_uid": [f"cleveland_{i:04d}" for i in range(1, n + 1)],
            "chol_was_zero_flag": [False] * n,
            "trestbps_was_zero_flag": [False] * n,
            "is_exact_feature_duplicate": [False] * n,
            "target_cad": np.tile([0, 1], n // 2),
        }
    )
    # Introduce controlled missingness and an exact duplicate row spanning records 0 & 1
    df.loc[1, df.columns.difference(["site_record_index", "patient_uid"])] = df.loc[
        0, df.columns.difference(["site_record_index", "patient_uid"])
    ]
    df.loc[4, "ca"] = np.nan
    df.loc[5, "thal"] = np.nan
    return df


def test_fit_on_train_only_no_test_leakage():
    df = _make_uci_sample_df(30)
    predictors = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
    X_train = df.iloc[:20][predictors].copy()
    X_test_a = df.iloc[20:][predictors].copy()
    X_test_b = df.iloc[20:][predictors].copy()
    X_test_b["chol"] = 9999.0  # Extreme perturbation in test split

    pipe_a = build_tabular_preprocessor(
        numeric_cols=["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "pct_predicted_max_hr", "st_depression_hr_ratio", "rate_pressure_proxy"],
        categorical_cols=["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"],
        feature_engineer=UCITabularFeatureEngineer(),
    )
    pipe_b = build_tabular_preprocessor(
        numeric_cols=["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "pct_predicted_max_hr", "st_depression_hr_ratio", "rate_pressure_proxy"],
        categorical_cols=["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"],
        feature_engineer=UCITabularFeatureEngineer(),
    )

    pipe_a.fit(X_train)
    pipe_b.fit(X_train)

    # Learned statistics must match X_train identically regardless of unseen X_test values.
    med_a = pipe_a.named_steps["column_transformer"].named_transformers_["num"].named_steps["imputer"].statistics_
    med_b = pipe_b.named_steps["column_transformer"].named_transformers_["num"].named_steps["imputer"].statistics_
    assert np.allclose(med_a, med_b)

    # Transforming X_train gives identical matrices; X_test_b reflects its shifted chol without altering train.
    assert np.allclose(pipe_a.transform(X_train), pipe_b.transform(X_train))
    assert not np.allclose(pipe_a.transform(X_test_a), pipe_b.transform(X_test_b))


def test_missing_categorical_kept_distinct_and_engineered_features_documented():
    df = _make_uci_sample_df(10)
    df.loc[0, "thal"] = np.nan
    predictors = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
    pipe = build_tabular_preprocessor(
        numeric_cols=["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "pct_predicted_max_hr", "st_depression_hr_ratio", "rate_pressure_proxy"],
        categorical_cols=["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"],
        feature_engineer=UCITabularFeatureEngineer(),
    )
    pipe.fit(df[predictors])
    names = list(pipe.named_steps["column_transformer"].get_feature_names_out())
    assert any("MISSING" in n for n in names)
    assert any("pct_predicted_max_hr" in n for n in names)


def test_z_alizadeh_and_ptbxl_feature_engineers_and_invalid_interval_flags():
    z_df = pd.DataFrame({"LDL": [120.0, 100.0], "HDL": [40.0, 0.0], "TG": [150.0, 200.0], "Neut": [60.0, 50.0], "Lymph": [30.0, 0.0], "PR": [80.0, 75.0], "BP": [120.0, 0.0]})
    z_out = ZAlizadehFeatureEngineer().transform(z_df)
    assert np.isclose(z_out.loc[0, "atherogenic_ldl_hdl_ratio"], 3.0)
    assert np.isclose(z_out.loc[0, "friedewald_non_hdl_chol"], 150.0)
    assert np.isnan(z_out.loc[1, "atherogenic_ldl_hdl_ratio"])
    assert np.isnan(z_out.loc[1, "neutrophil_lymphocyte_ratio"])
    assert np.isnan(z_out.loc[1, "resting_shock_index"])

    ecg_df = pd.DataFrame(
        {
            "HR__Global": [72.0, 310.0],
            "PR_Int_Global": [160.0, 10.0],
            "QRS_Dur_Global": [90.0, 420.0],
            "QT_IntBazett_Global": [420.0, 810.0],
            "QRS_AxisFront_Global": [10.0, 350.0],
            "T_AxisFront_Global": [350.0, 10.0],
            "ST_Amp80ms_I": [0.05, -0.25],
            "ST_Amp80ms_V2": [0.30, 0.10],
        }
    )
    ecg_eng = PTBXLFeatureEngineer().transform(ecg_df)
    assert np.allclose(ecg_eng["frontal_qrs_t_angle_deg"], [20.0, 20.0])
    assert np.allclose(ecg_eng["st80_max_abs_mv"], [0.30, 0.25])
    flags = _flag_unphysiological_ecg_intervals(ecg_df)
    assert flags["hr_out_of_bounds_20_250_bpm"] == 1
    assert flags["pr_out_of_bounds_50_500_ms"] == 1
    assert flags["qrs_out_of_bounds_30_300_ms"] == 1
    assert flags["qtc_bazett_gt_700_ms"] == 1


def test_reproducibility_duplicate_grouping_and_artifact_reuse_in_tempdir():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "datasets" / "processed").mkdir(parents=True)
        (root / "configs").mkdir()
        df = _make_uci_sample_df(40)
        df.to_csv(root / "datasets" / "processed" / "uci_heart_disease_cleaned.csv", index=False)

        cfg = load_phase3_config()
        cfg["tabular"]["z_alizadeh_sani_enabled"] = False
        cfg["tabular"]["uci_z_alizadeh_harmonized_external_enabled"] = False
        cfg["tabular"]["uci_multisite_enabled"] = False

        res1 = run_tabular_preprocessing(config=cfg, root_dir=root)
        bundle_dir = Path(res1["uci_heart_cleveland"]["output_dir"])
        X1_tr = np.load(bundle_dir / "X_train.npy")
        y1_tr = np.load(bundle_dir / "y_train.npy")

        res2 = run_tabular_preprocessing(config=cfg, root_dir=root)
        X2_tr = np.load(Path(res2["uci_heart_cleveland"]["output_dir"]) / "X_train.npy")
        y2_tr = np.load(Path(res2["uci_heart_cleveland"]["output_dir"]) / "y_train.npy")

        assert np.array_equal(X1_tr, X2_tr)
        assert np.array_equal(y1_tr, y2_tr)
        assert res1["uci_heart_cleveland"]["leakage_checks"]["train_val_exact_overlap"] == 0
        assert res1["uci_heart_cleveland"]["leakage_checks"]["train_test_exact_overlap"] == 0
        assert res1["uci_heart_cleveland"]["leakage_checks"]["val_test_exact_overlap"] == 0

        loaded_pipe = joblib.load(bundle_dir / "preprocessor.joblib")
        sample = df.iloc[:3][["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]]
        transformed = loaded_pipe.transform(sample)
        assert transformed.shape == (3, res1["uci_heart_cleveland"]["feature_count"])
        assert np.isfinite(transformed).all()


def test_real_phase3_generated_artifacts_when_present():
    """Verify full generated bundles, leakage checks, raw SHA-256, and report files."""
    cfg = load_phase3_config()
    model_ready_dir = Path(__file__).resolve().parents[1] / cfg["paths"]["model_ready_dir"]
    assert model_ready_dir.is_dir(), "Run `python scripts/run_phase3_preprocessing.py` before pytest."

    summary = validate_all_processed()
    expected_bundles = {
        "uci_heart_cleveland",
        "uci_heart_multisite",
        "z_alizadeh_sani_standalone",
        "uci_harmonized_cross_cohort",
        "ptbxl_ecg_structured",
        "uci_echocardiogram_baseline",
    }
    assert expected_bundles.issubset(set(summary["bundles"].keys()))

    # Verify PTB-XL patient-disjoint split & UCI Echo leaky column exclusion on saved metadata.
    ptbxl_meta = json.loads((model_ready_dir / "ptbxl_ecg_structured" / "split_metadata.json").read_text(encoding="utf-8"))
    assert ptbxl_meta["leakage_checks"]["patient_id_overlap"] == 0
    assert ptbxl_meta["leakage_checks"]["ecg_id_overlap"] == 0

    echo_schema = json.loads((model_ready_dir / "uci_echocardiogram_baseline" / "schema.json").read_text(encoding="utf-8"))
    for leaky_col in ("survival_months", "still_alive", "mult"):
        assert leaky_col in echo_schema["excluded_leaky_or_admin_columns"]
        assert leaky_col not in echo_schema["raw_input_columns"]

    reports_dir = Path(__file__).resolve().parents[1] / cfg["paths"]["reports_dir"]
    assert (reports_dir / "phase3_data_quality_report.md").is_file()
    assert (reports_dir / "phase3_data_quality_report.json").is_file()
    assert (reports_dir / "heart_attack_vs_panic_feasibility.md").is_file()
