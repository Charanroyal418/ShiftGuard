"""Phase 6 Explainable AI (XAI) unit and integration tests."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from data_processing.pipeline_utils import build_tabular_preprocessor
from explainability.counterfactuals import generate_bounded_counterfactual
from explainability.engine import ExplanationEngine, load_explanation_artifacts, save_explanation_artifacts
from explainability.feature_mapping import build_feature_mapping_table, group_attributions_to_original
from explainability.global_explain import compute_global_explanations
from explainability.quality import evaluate_explanation_quality
from explainability.reliability_explainer import explain_reliability_decision
from explainability.shap_explainer import build_explainer_adapter
from explainability.text_formatter import format_plain_language_explanation
from model_training.artifacts import ShiftGuardModelBundle, save_trained_artifact
from model_training.model_zoo import build_estimator
from model_training.task_registry import list_supported_task_ids
from reliability_experiments.calibration import fit_and_compare_calibrators
from reliability_experiments.conformal import fit_binary_conformal
from reliability_experiments.inference import save_reliability_artifacts
from reliability_experiments.ood import fit_ood_detectors


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _build_synthetic_xai_workspace(
    root: Path,
    model_name: str = "random_forest",
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, ShiftGuardModelBundle, dict]:
    rng = np.random.default_rng(42)
    raw_cols = ["age", "trestbps", "chol", "cp"]
    n_tr, n_va = 90, 30
    df_tr = pd.DataFrame(
        {
            "age": rng.integers(38, 75, size=n_tr).astype(float),
            "trestbps": rng.integers(105, 165, size=n_tr).astype(float),
            "chol": rng.integers(170, 290, size=n_tr).astype(float),
            "cp": rng.choice(["typical", "atypical", "asymptomatic"], size=n_tr),
        }
    )
    df_va = pd.DataFrame(
        {
            "age": rng.integers(38, 75, size=n_va).astype(float),
            "trestbps": rng.integers(105, 165, size=n_va).astype(float),
            "chol": rng.integers(170, 290, size=n_va).astype(float),
            "cp": rng.choice(["typical", "atypical", "asymptomatic"], size=n_va),
        }
    )
    # Deliberate non-linear / linear signal driven strongly by cp=='asymptomatic' & age
    y_tr = ((df_tr["age"] > 56) | (df_tr["cp"] == "asymptomatic") | (df_tr["trestbps"] > 150)).astype(int).to_numpy()
    y_va = ((df_va["age"] > 56) | (df_va["cp"] == "asymptomatic") | (df_va["trestbps"] > 150)).astype(int).to_numpy()

    prep = build_tabular_preprocessor(numeric_cols=["age", "trestbps", "chol"], categorical_cols=["cp"])
    X_tr = prep.fit_transform(df_tr)
    X_va = prep.transform(df_va)
    est = build_estimator(model_name, random_state=42).fit(X_tr, y_tr)
    feat_names = list(prep.named_steps["column_transformer"].get_feature_names_out())

    bundle = ShiftGuardModelBundle(
        task_id="heart_disease_cleveland",
        model_name=model_name,
        model_version="test-xai-v1",
        preprocessor=prep,
        estimator=est,
        raw_input_columns=raw_cols,
        transformed_feature_names=feat_names,
        label_mapping={"0": "No CAD", "1": "CAD Present"},
        selected_threshold=0.5,
        score_kind="probability",
        dataset_fingerprint="unit_xai_42",
        hyperparameters={"random_state": 42},
        random_seed=42,
        selection_status="selected",
    )
    save_trained_artifact(root / "saved_models" / "heart_disease_cleveland" / "selected_model", bundle, {})

    val_scores = est.predict_proba(X_va)[:, 1]
    cal_res = fit_and_compare_calibrators(est, X_tr, y_tr, val_scores, y_va, oof_cv_folds=3, min_samples_for_isotonic=100)
    calibrator = cal_res["selected_calibrator"]
    ood_det = fit_ood_detectors("heart_disease_cleveland", X_tr, X_va, feat_names, maha_quantile=0.98)
    conformal = fit_binary_conformal(y_va, calibrator.predict_positive_proba(val_scores), alpha=0.10, min_samples=25)
    policy = {
        "policy_version": "test-pol-v1",
        "task_id": "heart_disease_cleveland",
        "model_version": bundle.model_version,
        "decision_threshold": 0.5,
        "calibration_method": cal_res["selected_method"],
        "entropy_threshold_norm": 0.96,
        "ood_mahalanobis_threshold": max(float(ood_det.mahalanobis_threshold), 50.0),
        "max_missing_fraction_allowed": 0.40,
        "max_ecg_noise_flags_allowed": 2,
    }
    save_reliability_artifacts(root / "saved_models" / "heart_disease_cleveland" / "reliability", calibrator, ood_det, conformal, policy)

    adapter = build_explainer_adapter(
        "heart_disease_cleveland", model_name, est, X_tr, background_size=30, random_state=42
    )
    mapping = build_feature_mapping_table(feat_names, raw_cols, categorical_columns=["cp"])
    global_exp = compute_global_explanations(
        est,
        adapter,
        X_va,
        y_va,
        feat_names,
        mapping,
        max_samples=25,
        compute_pdp=True,
        top_k=5,
        random_state=42,
    )
    save_explanation_artifacts(
        root / "saved_models" / "heart_disease_cleveland" / "explainability",
        adapter,
        mapping,
        {"task_id": "heart_disease_cleveland", "explainer_version": "shiftguard-xai-v1.0", "model_name": model_name},
        global_exp,
    )
    return df_tr, df_va, X_tr, X_va, bundle, {"adapter": adapter, "mapping": mapping, "global": global_exp}


def test_explainer_selection_additivity_and_mapping_conservation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, _, X_tr, X_va, bundle, artifacts = _build_synthetic_xai_workspace(root, model_name="random_forest")
        adapter = artifacts["adapter"]
        mapping = artifacts["mapping"]
        assert adapter.explainer_method == "shap_tree_explainer"
        assert len(adapter.background_reference) <= 30

        shap_out = adapter.explain_matrix(bundle.estimator, X_va[:10])
        assert shap_out["shap_values"].shape == (10, X_va.shape[1])
        assert shap_out["additivity_max_abs_error"] < 1e-4

        grouped = group_attributions_to_original(shap_out["shap_values"][0], mapping)
        assert grouped["grouping_conservation_diff"] < 1e-5
        assert len(grouped["ranked_features"]) == len(["age", "trestbps", "chol", "cp"])


def test_linear_and_gradient_boosting_and_dummy_explainers() -> None:
    for mname, expected_method in [
        ("logistic_regression", "shap_linear_explainer"),
        ("gradient_boosting", ("shap_tree_explainer", "shap_permutation")),
        ("decision_tree", "shap_tree_explainer"),
        ("dummy", "prior_constant"),
    ]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, X_tr, X_va, bundle, artifacts = _build_synthetic_xai_workspace(root, model_name=mname)
            adapter = artifacts["adapter"]
            if isinstance(expected_method, tuple):
                assert adapter.explainer_method in expected_method
            else:
                assert adapter.explainer_method == expected_method
            out = adapter.explain_matrix(bundle.estimator, X_va[:5])
            assert out["shap_values"].shape == (5, X_va.shape[1])
            assert out["additivity_max_abs_error"] < 1e-2


def test_engine_accepted_abstained_invalid_unsupported_and_reload() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        df_tr, df_va, X_tr, X_va, bundle, artifacts = _build_synthetic_xai_workspace(root, model_name="random_forest")
        engine = ExplanationEngine(saved_models_dir=root / "saved_models")

        # Fresh-process artifact reload check
        reloaded = load_explanation_artifacts("heart_disease_cleveland", saved_models_dir=root / "saved_models")
        assert reloaded.metadata["pii_serialized"] is False
        assert reloaded.global_explanation is not None

        # Single vs batch consistency + ACCEPTED + counterfactual
        rec = df_va.iloc[0].to_dict()
        single = engine.explain("heart_disease_cleveland", rec, top_k=4, include_counterfactual=True, counterfactual_ref_df=df_tr)
        batch = engine.explain("heart_disease_cleveland", [rec, df_va.iloc[1].to_dict()], top_k=4)
        assert len(batch) == 2
        assert single["prediction_status"] == batch[0]["prediction_status"]
        if single["prediction_status"] == "ACCEPTED":
            assert len(single["feature_contributions"]) <= 4
            assert single["grouped_conservation_diff"] < 1e-5
            assert "statistical model behavior" in single["plain_language_summary"].lower()
            assert "clinical diagnosis" in single["plain_language_summary"].lower()
            if single["counterfactual_exploration"] is not None:
                assert "sex" not in str(single["counterfactual_exploration"].get("changes", {}))
            assert json.dumps(single)  # JSON serializable

        # INVALID_INPUT due to missing required schema columns
        inv = engine.explain("heart_disease_cleveland", {"age": 55.0})
        assert inv["prediction_status"] == "INVALID_INPUT"
        assert inv["feature_contributions"] == []
        assert inv["explanation_method"] == "none_withheld"
        assert inv["predicted_class"] is None

        # High missingness with full schema columns triggers ABSTAINED without leaking attributions
        miss_rec = {"age": None, "trestbps": None, "chol": None, "cp": None}
        miss_abs = engine.explain("heart_disease_cleveland", miss_rec)
        assert miss_abs["prediction_status"] == "ABSTAINED"
        assert miss_abs["feature_contributions"] == []
        assert miss_abs["predicted_class"] is None

        # ABSTAINED reliability decision (must hide class label & attributions)
        rel_row_abs = {
            "task_id": "heart_disease_cleveland",
            "prediction_status": "ABSTAINED",
            "predicted_class": None,
            "calibrated_probability": None,
            "uncertainty_score": 0.99,
            "ood_score": 120.0,
            "missing_fraction": 0.1,
            "abstention_reasons": ["HIGH_UNCERTAINTY", "OUT_OF_DISTRIBUTION"],
            "warnings": [],
            "disclaimer": "research only",
        }
        rel_exp = explain_reliability_decision(rel_row_abs, {"entropy_threshold_norm": 0.90, "ood_mahalanobis_threshold": 25.0, "max_missing_fraction_allowed": 0.35})
        assert "HIGH_UNCERTAINTY" in rel_exp["reason_codes"]
        assert "OUT_OF_DISTRIBUTION" in rel_exp["reason_codes"]
        assert len(rel_exp["next_steps"]) >= 1

        # UNSUPPORTED_TASK for blocked panic vs heart attack task
        blocked = engine.explain("acute_mi_vs_panic_attack", {"age": 48})
        assert blocked["prediction_status"] == "UNSUPPORTED_TASK"
        assert blocked["predicted_class"] is None
        assert blocked["feature_contributions"] == []
        assert blocked["explanation_method"] == "none_withheld"
        assert "cannot generate predictions" in blocked["plain_language_summary"].lower()

        # Global endpoint check
        glob = engine.explain_global("heart_disease_cleveland")
        assert len(glob["top_grouped_original_features"]) > 0
        assert isinstance(glob["agreement_metrics"]["shap_vs_permutation_spearman"], float)


def test_quality_evaluator_and_counterfactual_immutability() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        df_tr, df_va, X_tr, X_va, bundle, artifacts = _build_synthetic_xai_workspace(root, model_name="logistic_regression")
        q = evaluate_explanation_quality(
            "heart_disease_cleveland",
            bundle.model_name,
            bundle.estimator,
            artifacts["adapter"],
            X_tr,
            X_va[:12],
            artifacts["mapping"],
            background_size=30,
            eval_sample_limit=8,
            random_state=42,
        )
        assert q["additivity_max_abs_error"] < 1e-3
        assert q["repeated_stability_max_diff"] < 1e-6
        assert q["runtime_ms_per_sample"] >= 0.0
        assert "faithfulness_top3_pos_mask_mean_prob_drop" in q

        # Explicit age immutability check on counterfactuals
        from reliability_experiments.inference import load_task_reliability_artifacts
        rel = load_task_reliability_artifacts("heart_disease_cleveland", saved_models_dir=root / "saved_models")
        cf = generate_bounded_counterfactual(
            raw_record=df_va.iloc[0].to_dict(),
            raw_input_columns=bundle.raw_input_columns,
            continuous_columns=["age", "trestbps", "chol"],
            bundle=rel.model_bundle,
            calibrator=rel.calibrator,
            ood_detector=rel.ood_detector,
            feature_bounds_df=df_tr,
            decision_threshold=0.5,
            immutable_columns={"age", "sex"},
        )
        assert cf["status"] in {
            "counterfactual_found",
            "no_flip_found_within_plausible_bounds",
            "deferred_no_mutable_continuous_features",
        }
        for c in cf.get("changes", []):
            assert c["feature"] not in {"age", "sex"}

        txt = format_plain_language_explanation(
            {
                "task_id": "heart_disease_cleveland",
                "prediction_status": "ACCEPTED",
                "predicted_label": "CAD Present",
                "output_scale": "probability",
                "feature_contributions": [{"feature": "cp", "contribution": 0.4, "raw_value": "asymptomatic", "unit": "category"}],
                "reliability_explanation": {"prediction_status": "ACCEPTED"},
            }
        )
        assert "cp (+0.4000)" in txt and "clinical diagnosis" in txt.lower()


def test_real_phase6_artifacts_and_reports_if_generated() -> None:
    master_p = PROJECT_ROOT / "reports" / "phase6" / "phase6_xai_report.json"
    if not master_p.is_file():
        return
    master = json.loads(master_p.read_text(encoding="utf-8"))
    for tid in list_supported_task_ids(include_exploratory=True):
        assert tid in master["supported_tasks"]
        rep = master["supported_tasks"][tid]
        assert rep["quality_and_faithfulness"]["additivity_max_abs_error"] < 1e-2
        assert rep["quality_and_faithfulness"]["grouped_conservation_max_diff"] < 1e-4
        xai_dir = PROJECT_ROOT / "saved_models" / tid / "explainability"
        assert (xai_dir / "explainer_adapter.joblib").is_file()
        assert (xai_dir / "feature_mapping.json").is_file()
        assert (xai_dir / "explainer_metadata.json").is_file()
        assert (xai_dir / "global_explanation.json").is_file()
    assert "acute_mi_vs_panic_attack" in master["blocked_or_deferred_tasks"]
    assert master["blocked_or_deferred_tasks"]["acute_mi_vs_panic_attack"]["engine_response"]["prediction_status"] == "UNSUPPORTED_TASK"
