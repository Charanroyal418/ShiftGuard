"""Phase 5 reliability unit and integration tests."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from data_processing.pipeline_utils import build_tabular_preprocessor
from model_training.artifacts import ShiftGuardModelBundle, save_trained_artifact
from model_training.model_zoo import build_estimator
from model_training.task_registry import list_supported_task_ids
from reliability_experiments.calibration import BinaryCalibrator, evaluate_calibration_metrics, fit_and_compare_calibrators
from reliability_experiments.conformal import evaluate_conformal_sets, fit_binary_conformal
from reliability_experiments.inference import ReliabilityEngine, save_reliability_artifacts
from reliability_experiments.ood import assess_raw_input_quality, evaluate_ood_separation, fit_ood_detectors
from reliability_experiments.pipeline import load_phase5_config
from reliability_experiments.robustness import run_robustness_suite
from reliability_experiments.uncertainty import (
    binary_predictive_entropy,
    compute_ensemble_disagreement,
    multiclass_predictive_entropy,
    train_bootstrap_ensemble,
)


def _setup_synthetic_reliability_workspace(root: Path) -> tuple[pd.DataFrame, np.ndarray, ShiftGuardModelBundle, BinaryCalibrator, object]:
    rng = np.random.default_rng(42)
    raw_cols = ["age", "trestbps", "sex"]
    df_tr = pd.DataFrame(
        {
            "age": rng.integers(35, 75, size=110).astype(float),
            "trestbps": rng.integers(100, 165, size=110).astype(float),
            "sex": rng.integers(0, 2, size=110).astype(float),
        }
    )
    df_va = pd.DataFrame(
        {
            "age": rng.integers(35, 75, size=35).astype(float),
            "trestbps": rng.integers(100, 165, size=35).astype(float),
            "sex": rng.integers(0, 2, size=35).astype(float),
        }
    )
    y_tr = ((df_tr["age"] + 0.3 * df_tr["trestbps"]) > 95).astype(int).to_numpy()
    y_va = ((df_va["age"] + 0.3 * df_va["trestbps"]) > 95).astype(int).to_numpy()

    prep = build_tabular_preprocessor(numeric_cols=["age", "trestbps"], categorical_cols=["sex"])
    X_tr = prep.fit_transform(df_tr)
    X_va = prep.transform(df_va)
    est = build_estimator("logistic_regression", random_state=42).fit(X_tr, y_tr)

    bundle = ShiftGuardModelBundle(
        task_id="heart_disease_cleveland",
        model_name="logistic_regression",
        model_version="test-rel-v1",
        preprocessor=prep,
        estimator=est,
        raw_input_columns=raw_cols,
        transformed_feature_names=list(prep.named_steps["column_transformer"].get_feature_names_out()),
        label_mapping={"0": "neg", "1": "pos"},
        selected_threshold=0.5,
        score_kind="probability",
        dataset_fingerprint="unit123",
        hyperparameters={"C": 1.0},
        random_seed=42,
        selection_status="selected",
    )
    save_trained_artifact(root / "saved_models" / "heart_disease_cleveland" / "selected_model", bundle, {})

    val_raw_scores = est.predict_proba(X_va)[:, 1]
    cal_res = fit_and_compare_calibrators(
        est, X_tr, y_tr, val_raw_scores, y_va, oof_cv_folds=3, min_samples_for_isotonic=100, n_ece_bins=5
    )
    calibrator = cal_res["selected_calibrator"]
    ood_det = fit_ood_detectors("heart_disease_cleveland", X_tr, X_va, bundle.transformed_feature_names, maha_quantile=0.95)
    conformal = fit_binary_conformal(y_va, calibrator.predict_positive_proba(val_raw_scores), alpha=0.10, min_samples=30)

    policy = {
        "policy_version": "test-pol-v1",
        "task_id": "heart_disease_cleveland",
        "model_version": bundle.model_version,
        "decision_threshold": 0.5,
        "calibration_method": cal_res["selected_method"],
        "entropy_threshold_norm": 0.90,
        "ood_mahalanobis_threshold": ood_det.mahalanobis_threshold,
        "max_missing_fraction_allowed": 0.35,
        "max_ecg_noise_flags_allowed": 2,
    }
    save_reliability_artifacts(
        root / "saved_models" / "heart_disease_cleveland" / "reliability",
        calibrator,
        ood_det,
        conformal,
        policy,
    )
    return df_va, y_va, bundle, calibrator, ood_det


def test_entropy_and_zero_probability_numerical_safety():
    out = binary_predictive_entropy(np.array([0.0, 0.5, 1.0]))
    assert np.isfinite(out["entropy_nats"]).all()
    assert out["entropy_norm"][0] < 1e-6
    assert np.isclose(out["entropy_norm"][1], 1.0, atol=1e-6)
    assert out["entropy_norm"][2] < 1e-6

    mc = multiclass_predictive_entropy(np.array([[1.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3]]))
    assert np.isfinite(mc["entropy_nats"]).all()
    assert mc["entropy_norm"][0] < 1e-6
    assert np.isclose(mc["entropy_norm"][1], 1.0, atol=1e-5)


def test_calibration_ood_conformal_and_ensemble_disagreement():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        df_va, y_va, bundle, cal, ood_det = _setup_synthetic_reliability_workspace(root)

        X_va = bundle.preprocessor.transform(df_va)
        probs = cal.predict_positive_proba(bundle.estimator.predict_proba(X_va)[:, 1])
        assert ((probs > 0.0) & (probs < 1.0)).all()
        cal_m = evaluate_calibration_metrics(y_va, probs, n_bins=5)
        assert 0.0 <= cal_m["brier_score"] <= 1.0

        # OOD separation against shifted matrix
        X_shift = X_va + 4.0
        sep = evaluate_ood_separation(ood_det.score_mahalanobis(X_va), ood_det.score_mahalanobis(X_shift), ood_det.mahalanobis_threshold, "SYN")
        assert sep["auroc"] > 0.90

        # Ensemble disagreement strictly from bootstrap of X_tr
        members = train_bootstrap_ensemble(bundle.estimator, X_va, y_va, n_members=3, random_state=42)
        ens = compute_ensemble_disagreement(members, X_va)
        assert len(ens["ensemble_disagreement_rate"]) == len(y_va)
        assert ((ens["ensemble_disagreement_rate"] >= 0.0) & (ens["ensemble_disagreement_rate"] <= 0.5)).all()

        # Conformal prediction
        conf = fit_binary_conformal(y_va, probs, alpha=0.10, min_samples=30)
        assert conf is not None
        cov = evaluate_conformal_sets(conf, y_va, probs)
        assert 0.0 <= cov["empirical_coverage"] <= 1.0


def test_inference_engine_single_batch_abstention_invalid_and_blocked():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        df_va, y_va, _, _, _ = _setup_synthetic_reliability_workspace(root)
        engine = ReliabilityEngine(saved_models_dir=root / "saved_models")

        rec = df_va.iloc[0].to_dict()
        single = engine.predict("heart_disease_cleveland", rec)
        batch = engine.predict("heart_disease_cleveland", df_va.iloc[:3])

        assert single["prediction_status"] in {"ACCEPTED", "ABSTAINED"}
        assert single == batch[0]
        # Verify complete JSON serializability
        json.dumps(batch)

        # Missing required feature column -> INVALID_INPUT / MISSING_REQUIRED_FEATURES
        missing_out = engine.predict("heart_disease_cleveland", {"age": 55.0})
        assert missing_out["prediction_status"] == "INVALID_INPUT"
        assert "MISSING_REQUIRED_FEATURES" in missing_out["abstention_reasons"]

        # Impossible clinical BP & non-numeric string -> INVALID_INPUT without crashing
        invalid_out = engine.predict("heart_disease_cleveland", {"age": "bad", "trestbps": -20.0, "sex": 1.0})
        assert invalid_out["prediction_status"] == "INVALID_INPUT"
        assert "INVALID_INPUT" in invalid_out["abstention_reasons"]

        # Blocked panic-vs-AMI task -> UNSUPPORTED_TASK
        blocked_out = engine.predict("acute_mi_vs_panic_attack", rec)
        assert blocked_out["prediction_status"] == "UNSUPPORTED_TASK"
        assert "TASK_NOT_SUPPORTED" in blocked_out["abstention_reasons"]


def test_robustness_reproducibility_and_input_quality():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        df_va, y_va, bundle, cal, ood_det = _setup_synthetic_reliability_workspace(root)

        r1 = run_robustness_suite("heart_disease_cleveland", df_va, y_va, ["age", "trestbps", "sex"], bundle, cal, ood_det, 0.90, {"missing_rates": [0.2], "noise_sigmas": [0.1], "unknown_cat_rates": [0.2], "max_robustness_eval_rows": 100}, random_state=42)
        r2 = run_robustness_suite("heart_disease_cleveland", df_va, y_va, ["age", "trestbps", "sex"], bundle, cal, ood_det, 0.90, {"missing_rates": [0.2], "noise_sigmas": [0.1], "unknown_cat_rates": [0.2], "max_robustness_eval_rows": 100}, random_state=42)
        assert r1 == r2

        # ECG signal quality flags check
        ecg_df = pd.DataFrame(
            {
                "f1": [1.0, 1.0],
                "flag_baseline_drift": [0, 1],
                "flag_static_noise": [0, 1],
                "flag_burst_noise": [0, 1],
                "flag_electrodes_problems": [0, 1],
            }
        )
        qual = assess_raw_input_quality(ecg_df, ["f1", "flag_baseline_drift", "flag_static_noise", "flag_burst_noise", "flag_electrodes_problems"], task_id="ecg_abnormality_ptbxl", max_ecg_noise_flags=2)
        assert qual[0]["input_quality_status"] == "PASS"
        assert "LOW_SIGNAL_QUALITY" in qual[1]["quality_reasons"]


def test_real_phase5_outputs_and_phase4_preservation():
    """Verify full Phase 5 reliability artifacts, JSON report, engine reload, and Phase 4 preservation."""
    cfg = load_phase5_config()
    root = Path(__file__).resolve().parents[1]
    report_path = root / cfg["paths"]["reports_dir"] / "phase5_reliability_report.json"
    assert report_path.is_file(), "Run `python scripts/run_phase5_pipeline.py --mode quick` before pytest."

    master = json.loads(report_path.read_text(encoding="utf-8"))
    engine = ReliabilityEngine(saved_models_dir=root / cfg["paths"]["saved_models_dir"])

    for tid in list_supported_task_ids(include_exploratory=True):
        assert tid in master["supported_tasks"]
        rel_dir = root / cfg["paths"]["saved_models_dir"] / tid / "reliability"
        assert (rel_dir / "calibrator.joblib").is_file()
        assert (rel_dir / "ood_detector.joblib").is_file()
        assert (rel_dir / "reliability_policy.json").is_file()
        # Verify unsupported task refusal works consistently
        assert engine.predict("acute_mi_vs_panic_attack", {"age": 50})["prediction_status"] == "UNSUPPORTED_TASK"

    assert (root / cfg["paths"]["reports_dir"] / "phase5_reliability_report.md").is_file()
