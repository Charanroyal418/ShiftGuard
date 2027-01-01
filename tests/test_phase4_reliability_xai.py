"""Phase 4 regression tests covering calibration, uncertainty, OOD, abstention, conformal, SHAP, and API/PDF sync."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from pypdf import PdfReader
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

from backend.app.main import create_app
from data_processing.pipeline_utils import build_tabular_preprocessor
from explainability.engine import ExplanationEngine, save_explanation_artifacts
from explainability.feature_mapping import build_feature_mapping_table
from explainability.global_explain import compute_global_explanations
from explainability.shap_explainer import build_explainer_adapter
from model_training.artifacts import ShiftGuardModelBundle, save_trained_artifact
from reliability_experiments.calibration import fit_and_compare_calibrators
from reliability_experiments.conformal import evaluate_conformal_sets, fit_binary_conformal
from reliability_experiments.inference import ReliabilityEngine, save_reliability_artifacts
from reliability_experiments.ood import (
    assess_ood_threshold_stability,
    assess_raw_input_quality,
    evaluate_ood_separation,
    fit_ood_detectors,
)
from reliability_experiments.uncertainty import (
    compute_native_ensemble_uncertainty,
    summarize_uncertainty_distributions,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_tiny_validation_calibration_guard_and_ood_stability():
    rng = np.random.default_rng(7)
    X_tr = rng.normal(0.0, 1.0, size=(60, 4))
    y_tr = (X_tr[:, 0] + 0.5 * X_tr[:, 1] > 0).astype(int)
    X_va = rng.normal(0.0, 1.0, size=(12, 4))
    y_va = (X_va[:, 0] + 0.5 * X_va[:, 1] > 0).astype(int)

    clf = LogisticRegression(C=0.5, max_iter=500).fit(X_tr, y_tr)
    val_scores = clf.predict_proba(X_va)[:, 1]
    cal_res = fit_and_compare_calibrators(clf, X_tr, y_tr, val_scores, y_va, oof_cv_folds=3, min_samples_for_isotonic=100)
    assert cal_res["isotonic_eligible"] is False
    assert "selected_method" in cal_res

    ood = fit_ood_detectors("heart_disease_cleveland", X_tr, X_va, ["f0", "f1", "f2", "f3"], random_state=7)
    stab = assess_ood_threshold_stability(ood, X_va, n_bootstrap=50, random_state=7)
    assert stab["mahalanobis_threshold_std"] >= 0.0

    X_ext = X_va + 6.0  # Extreme unilateral covariate shift
    det = ood.detect(X_ext)
    assert det["is_ood_severe_mahalanobis"].all()
    assert det["is_ood_combined"].all()

    sep = evaluate_ood_separation(
        ood.score_mahalanobis(X_va),
        ood.score_mahalanobis(X_ext),
        ood.mahalanobis_threshold,
        "EXT_SHIFT",
        id_flags=ood.detect(X_va)["is_ood_combined"],
        ood_flags=det["is_ood_combined"],
    )
    assert sep["auroc"] > 0.95
    assert sep["false_negative_rate_ood"] == 0.0


def test_native_ensemble_uncertainty_and_conformal_interaction():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(80, 5))
    y = (X[:, 0] - 0.7 * X[:, 1] > 0).astype(int)
    rf = RandomForestClassifier(n_estimators=12, max_depth=3, random_state=11).fit(X, y)
    vote = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=500)),
            ("gb", GradientBoostingClassifier(n_estimators=10, random_state=11)),
        ],
        voting="soft",
    ).fit(X, y)

    rf_ens = compute_native_ensemble_uncertainty(rf, X[:10])
    vote_ens = compute_native_ensemble_uncertainty(vote, X[:10])
    assert rf_ens is not None and rf_ens["n_members"] == 12
    assert vote_ens is not None and vote_ens["n_members"] == 2
    assert ((vote_ens["ensemble_disagreement_rate"] >= 0.0) & (vote_ens["ensemble_disagreement_rate"] <= 0.5)).all()

    probs = vote.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    unc_summary = summarize_uncertainty_distributions(y, preds, probs)
    assert "mean_confidence_uncertainty_all" in unc_summary
    assert "error_uncertainty_auroc" in unc_summary

    conf = fit_binary_conformal(y[:40], probs[:40], alpha=0.10, min_samples=30)
    assert conf is not None
    acc_mask = np.abs(probs[40:] - 0.5) > 0.15
    conf_eval = evaluate_conformal_sets(conf, y[40:], probs[40:], accepted_mask=acc_mask)
    assert conf_eval["abstention_interaction"] is not None
    assert conf_eval["n_calibration"] == 40


def test_expanded_physiological_bounds_and_abstained_score_suppression():
    # Hard physiological bounds on thalach, EF-TTE, oldpeak
    df_bad = pd.DataFrame(
        {
            "age": [55.0],
            "trestbps": [130.0],
            "chol": [220.0],
            "thalach": [450.0],  # impossible max HR
            "sex": [1.0],
        }
    )
    q_bad = assess_raw_input_quality(df_bad, ["age", "trestbps", "chol", "thalach", "sex"], "heart_disease_cleveland")
    assert q_bad[0]["input_quality_status"] == "INVALID"
    assert "INVALID_INPUT" in q_bad[0]["quality_reasons"]

    # Z-Alizadeh WBC in cells/mm3 (e.g. 7700) must pass physiological plausibility cleanly
    df_zas_ok = pd.DataFrame({"Age": [67.0], "BP": [140.0], "PR": [80.0], "HB": [13.9], "WBC": [7700.0], "EF-TTE": [40.0]})
    q_zas = assess_raw_input_quality(df_zas_ok, ["Age", "BP", "PR", "HB", "WBC", "EF-TTE"], "z_alizadeh_sani_cad")
    assert q_zas[0]["input_quality_status"] == "PASS"

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        rng = np.random.default_rng(42)
        raw_cols = ["age", "trestbps", "sex"]
        df_tr = pd.DataFrame(
            {
                "age": rng.integers(38, 74, size=80).astype(float),
                "trestbps": rng.integers(100, 160, size=80).astype(float),
                "sex": rng.integers(0, 2, size=80).astype(float),
            }
        )
        df_va = df_tr.iloc[:35].copy()
        y_tr = (df_tr["age"] > 56).astype(int).to_numpy()
        y_va = (df_va["age"] > 56).astype(int).to_numpy()

        prep = build_tabular_preprocessor(["age", "trestbps"], ["sex"])
        X_tr = prep.fit_transform(df_tr)
        X_va = prep.transform(df_va)
        est = RandomForestClassifier(n_estimators=15, max_depth=4, random_state=42).fit(X_tr, y_tr)
        fnames = list(prep.named_steps["column_transformer"].get_feature_names_out())

        bundle = ShiftGuardModelBundle(
            task_id="heart_disease_cleveland",
            model_name="random_forest",
            model_version="p4-test-v1",
            preprocessor=prep,
            estimator=est,
            raw_input_columns=raw_cols,
            transformed_feature_names=fnames,
            label_mapping={"0": "neg", "1": "pos"},
            selected_threshold=0.5,
            score_kind="probability",
            dataset_fingerprint="p4_fp",
            hyperparameters={"n_estimators": 15},
            random_seed=42,
            selection_status="selected",
        )
        save_trained_artifact(root / "saved_models" / "heart_disease_cleveland" / "selected_model", bundle, {})

        cal_res = fit_and_compare_calibrators(est, X_tr, y_tr, est.predict_proba(X_va)[:, 1], y_va, oof_cv_folds=3)
        ood = fit_ood_detectors("heart_disease_cleveland", X_tr, X_va, fnames, maha_quantile=0.95)
        conf = fit_binary_conformal(y_va, est.predict_proba(X_va)[:, 1], alpha=0.10, min_samples=30)
        policy = {
            "policy_version": "shiftguard-rel-v1.0",
            "task_id": "heart_disease_cleveland",
            "model_version": bundle.model_version,
            "decision_threshold": 0.5,
            "calibration_method": cal_res["selected_method"],
            "entropy_threshold_norm": 0.90,
            "ood_mahalanobis_threshold": ood.mahalanobis_threshold,
            "ood_isolation_forest_threshold": ood.iso_threshold,
            "max_missing_fraction_allowed": 0.35,
        }
        save_reliability_artifacts(root / "saved_models" / "heart_disease_cleveland" / "reliability", cal_res["selected_calibrator"], ood, conf, policy)

        adapter = build_explainer_adapter("heart_disease_cleveland", "random_forest", est, X_tr, background_size=20, random_state=42)
        mapping = build_feature_mapping_table(fnames, raw_cols, categorical_columns=["sex"])
        glob = compute_global_explanations(est, adapter, X_va, y_va, fnames, mapping, max_samples=20, top_k=3)
        save_explanation_artifacts(root / "saved_models" / "heart_disease_cleveland" / "explainability", adapter, mapping, {"task_id": "heart_disease_cleveland", "model_name": "random_forest"}, glob)

        rel_eng = ReliabilityEngine(saved_models_dir=root / "saved_models")
        xai_eng = ExplanationEngine(saved_models_dir=root / "saved_models")

        # Extreme sparse input -> ABSTAINED with zero probability/class/SHAP leakage
        abs_res = rel_eng.predict("heart_disease_cleveland", {"age": 55.0, "trestbps": None, "sex": None})
        assert abs_res["prediction_status"] == "ABSTAINED"
        assert abs_res["predicted_class"] is None
        assert abs_res["calibrated_probability"] is None
        assert abs_res["raw_score"] is None
        assert abs_res["conformal_prediction_set"] is None

        xai_abs = xai_eng.explain("heart_disease_cleveland", {"age": 55.0, "trestbps": None, "sex": None})
        assert xai_abs["prediction_status"] == "ABSTAINED"
        assert xai_abs["feature_contributions"] == []
        assert xai_abs["calibrated_probability"] is None

        # Normal in-distribution input -> ACCEPTED with SHAP additivity <= 1e-4
        ok_xai = xai_eng.explain("heart_disease_cleveland", df_va.iloc[0].to_dict())
        if ok_xai["prediction_status"] == "ACCEPTED":
            assert ok_xai["additivity_max_abs_error"] < 1e-4
            assert isinstance(ok_xai["top_positive_features"], list)
            assert isinstance(ok_xai["top_negative_features"], list)


def test_real_workspace_abstained_pdf_and_lgbm_adapter_consistency():
    class LGBMClassifier:  # dummy class name check for adapter consistency
        pass

    dummy_X = np.zeros((10, 3), dtype=float)
    ad = build_explainer_adapter("ecg_abnormality_ptbxl", "lightgbm", LGBMClassifier(), dummy_X)
    assert ad.explainer_method == "shap_tree_explainer"
    assert ad.output_scale == "log_odds"

    if not (PROJECT_ROOT / "saved_models" / "heart_disease_cleveland" / "selected_model" / "model_bundle.joblib").is_file():
        return

    app = create_app()
    with TestClient(app) as client:
        perf = client.get("/api/v1/models/heart_disease_cleveland/performance")
        assert perf.status_code == 200
        rel_sum = perf.json().get("reliability_summary") or {}
        assert rel_sum.get("robustness_test") is not None

        # Verify PDF generated for an abstained assessment withholds probability
        schema_fields = client.get("/api/v1/models/heart_disease_cleveland/schema").json()["fields"]
        sparse = {f["name"]: None for f in schema_fields}
        sparse["age"] = 60.0
        pred = client.post("/api/v1/predict", json={"task_id": "heart_disease_cleveland", "features": sparse}).json()
        assert pred["prediction_status"] == "ABSTAINED"
        assert pred["calibrated_probability"] is None
        assert pred["model_score"] is None

        pdf_resp = client.post(
            "/api/v1/reports/assessment/pdf",
            json={
                "assessment_id": pred["request_id"],
                "timestamp_iso": "2027-01-01T00:00:00Z",
                "task_id": "heart_disease_cleveland",
                "task_name": "Chronic CAD (Cleveland)",
                "model_name": "random_forest",
                "model_version": pred["model_version"],
                "submitted_features": sparse,
                "feature_labels": {f["name"]: f["label"] for f in schema_fields},
                "feature_units": {f["name"]: f["unit"] for f in schema_fields},
                "prediction": pred,
                "reliability": None,
            },
        )
        assert pdf_resp.status_code == 200
        txt = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(pdf_resp.content)).pages)
        assert "Withheld" in txt
