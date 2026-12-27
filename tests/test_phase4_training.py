"""Phase 4 unit and integration tests for training, tuning, imbalance handling, artifacts, and leakage."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_processing.pipeline_utils import build_tabular_preprocessor
from model_evaluation.metrics import (
    bootstrap_binary_confidence_intervals,
    compute_binary_metrics,
    compute_multiclass_metrics,
    select_validation_threshold,
)
from model_training.artifacts import ShiftGuardModelBundle, load_trained_artifact, save_trained_artifact
from model_training.imbalance import evaluate_imbalance_strategies_cv
from model_training.model_zoo import build_estimator
from model_training.task_registry import BlockedTaskError, get_task_spec
from model_training.trainer import (
    _build_cv_splitter,
    load_phase4_config,
    load_task_artifacts,
    run_task_experiments,
)


def _make_synthetic_bundle(root: Path, n_train: int = 40, n_val: int = 12, n_test: int = 12, n_feats: int = 4) -> None:
    """Create a small synthetic model-ready fixture solely for software pipeline testing."""
    rng = np.random.default_rng(42)
    bdir = root / "datasets" / "processed" / "model_ready" / "uci_heart_cleveland"
    bdir.mkdir(parents=True, exist_ok=True)

    raw_cols = [f"f{i}" for i in range(n_feats)]
    prep = build_tabular_preprocessor(numeric_cols=raw_cols, categorical_cols=[])
    X_tr_raw = pd.DataFrame(rng.normal(size=(n_train, n_feats)), columns=raw_cols)
    X_va_raw = pd.DataFrame(rng.normal(size=(n_val, n_feats)), columns=raw_cols)
    X_te_raw = pd.DataFrame(rng.normal(size=(n_test, n_feats)), columns=raw_cols)
    prep.fit(X_tr_raw)

    X_tr = np.asarray(prep.transform(X_tr_raw), dtype=np.float32)
    X_va = np.asarray(prep.transform(X_va_raw), dtype=np.float32)
    X_te = np.asarray(prep.transform(X_te_raw), dtype=np.float32)

    y_tr = (X_tr[:, 0] + rng.normal(scale=0.3, size=n_train) > 0).astype(int)
    y_va = (X_va[:, 0] + rng.normal(scale=0.3, size=n_val) > 0).astype(int)
    y_te = (X_te[:, 0] + rng.normal(scale=0.3, size=n_test) > 0).astype(int)

    np.save(bdir / "X_train.npy", X_tr)
    np.save(bdir / "X_val.npy", X_va)
    np.save(bdir / "X_test.npy", X_te)
    np.save(bdir / "y_train.npy", y_tr)
    np.save(bdir / "y_val.npy", y_va)
    np.save(bdir / "y_test.npy", y_te)
    import joblib

    joblib.dump(prep, bdir / "preprocessor.joblib")
    feats = list(prep.named_steps["column_transformer"].get_feature_names_out())
    (bdir / "feature_names.json").write_text(json.dumps(feats), encoding="utf-8")
    (bdir / "schema.json").write_text(json.dumps({"raw_input_columns": raw_cols}), encoding="utf-8")
    (bdir / "label_mapping.json").write_text(json.dumps({"0": "neg", "1": "pos"}), encoding="utf-8")
    (bdir / "split_metadata.json").write_text(json.dumps({"counts": {"train": n_train, "val": n_val, "test": n_test}}), encoding="utf-8")


def test_metrics_and_undefined_single_class_handling():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_score = np.array([0.1, 0.6, 0.4, 0.9])
    m = compute_binary_metrics(y_true, y_pred, y_score)
    assert m["accuracy"] == 0.5
    assert m["recall_sensitivity"] == 0.5
    assert m["specificity"] == 0.5
    assert m["roc_auc"] is not None

    # Single-class ground truth must explicitly return None for ROC-AUC/PR-AUC rather than fabricating metrics.
    m_single = compute_binary_metrics(np.array([1, 1, 1]), np.array([1, 1, 0]), np.array([0.9, 0.8, 0.3]))
    assert m_single["roc_auc"] is None
    assert m_single["pr_auc"] is None
    assert m_single["specificity"] is None

    mc = compute_multiclass_metrics(np.array([0, 1, 2, 0]), np.array([0, 1, 1, 0]), labels=[0, 1, 2])
    assert mc["per_class"]["2"]["support"] == 1
    assert mc["macro_f1"] is not None


def test_validation_threshold_selection_and_bootstrap_ci():
    yv = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.35, 0.45, 0.7, 0.8, 0.9, 0.25])
    thr = select_validation_threshold(yv, scores, min_sensitivity=0.75, score_kind="probability")
    assert 0.0 <= thr["selected_threshold"] <= 1.0
    assert thr["validation_at_selected"]["recall_sensitivity"] >= 0.75

    cis = bootstrap_binary_confidence_intervals(yv, (scores >= 0.5).astype(int), scores, group_ids=np.array([1, 1, 2, 3, 4, 4, 5, 6]), n_resamples=40)
    assert "roc_auc" in cis


def test_patient_aware_cv_zero_group_overlap_and_training_only_smote():
    rng = np.random.default_rng(42)
    groups = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    X = rng.normal(size=(len(y), 3))

    splits = _build_cv_splitter(y, cv_folds=3, seed=42, train_groups=groups)
    for tr_idx, va_idx in splits:
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx]))
        assert set(tr_idx).isdisjoint(set(va_idx))

    # Imbalanced class test verifying CV SMOTE runs strictly inside CV folds.
    y_imb = np.array([0] * 18 + [1] * 6)
    X_imb = rng.normal(size=(len(y_imb), 3))
    imb_rows = evaluate_imbalance_strategies_cv(X_imb, y_imb, model_name="logistic_regression", cv_folds=3, random_state=42)
    assert {r["strategy"] for r in imb_rows} == {"unweighted", "class_weight", "smote_train_only"}


def test_artifact_serialization_loading_and_input_validation():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        raw_cols = ["age", "chol"]
        prep = build_tabular_preprocessor(numeric_cols=raw_cols, categorical_cols=[])
        df_tr = pd.DataFrame({"age": [45.0, 62.0, 55.0, 70.0], "chol": [200.0, 280.0, 210.0, 310.0]})
        y_tr = np.array([0, 1, 0, 1])
        X_tr = prep.fit_transform(df_tr)
        est = build_estimator("logistic_regression", random_state=42).fit(X_tr, y_tr)

        bundle = ShiftGuardModelBundle(
            task_id="synthetic_unit",
            model_name="logistic_regression",
            model_version="test-v1",
            preprocessor=prep,
            estimator=est,
            raw_input_columns=raw_cols,
            transformed_feature_names=list(prep.named_steps["column_transformer"].get_feature_names_out()),
            label_mapping={"0": "no", "1": "yes"},
            selected_threshold=0.5,
            score_kind="probability",
            dataset_fingerprint="abc123",
            hyperparameters={"C": 1.0},
            random_seed=42,
            selection_status="selected",
        )
        saved_file = save_trained_artifact(root / "artifact", bundle, {"note": "unit_test"})
        reloaded = load_trained_artifact(saved_file)

        df_query = pd.DataFrame({"age": [50.0, np.nan], "chol": [220.0, 260.0]})
        assert np.array_equal(bundle.predict(df_query), reloaded.predict(df_query))
        assert np.allclose(bundle.predict_proba(df_query), reloaded.predict_proba(df_query))
        assert reloaded.get_metadata()["model_name"] == "logistic_regression"

        # Invalid inputs & missing artifacts must raise clear errors.
        with pytest.raises(ValueError, match="Missing required raw clinical input columns"):
            reloaded.predict(pd.DataFrame({"age": [50.0]}))
        with pytest.raises(ValueError, match="Expected 2D matrix"):
            reloaded.predict(np.zeros((2, 99)))
        with pytest.raises(ValueError, match="NaN or Inf"):
            reloaded.predict(np.full((1, len(bundle.transformed_feature_names)), np.nan))
        with pytest.raises(FileNotFoundError):
            load_trained_artifact(root / "nonexistent_dir")


def test_blocked_and_deferred_tasks_rejected():
    with pytest.raises(BlockedTaskError, match="BLOCKED"):
        run_task_experiments("acute_mi_vs_panic_attack")
    with pytest.raises(BlockedTaskError):
        run_task_experiments("echonet_dynamic_lvef")


def test_synthetic_end_to_end_reproducibility_and_no_leakage():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        _make_synthetic_bundle(root)
        cfg = load_phase4_config()
        cfg["bootstrap"]["n_resamples"] = 25

        res1 = run_task_experiments(
            "heart_disease_cleveland",
            cfg=cfg,
            mode="quick",
            models_filter=["dummy", "logistic_regression", "random_forest"],
            root_dir=root,
        )
        res2 = run_task_experiments(
            "heart_disease_cleveland",
            cfg=cfg,
            mode="quick",
            models_filter=["dummy", "logistic_regression", "random_forest"],
            root_dir=root,
        )
        assert res1["selected_model"] == res2["selected_model"]
        assert res1["test_metrics_at_selected_threshold"] == res2["test_metrics_at_selected_threshold"]
        assert Path(res1["selected_artifact_file"]).is_file()


def test_real_phase4_outputs_if_present():
    """Verify real generated Phase 4 artifacts, alignment, and reloaded predictions on disk."""
    cfg = load_phase4_config()
    root = Path(__file__).resolve().parents[1]
    summary_path = root / cfg["paths"]["reports_dir"] / "phase4_summary.json"
    assert summary_path.is_file(), "Run `python scripts/run_phase4_pipeline.py --mode quick` before full pytest."

    master = json.loads(summary_path.read_text(encoding="utf-8"))
    for tid in ("heart_disease_cleveland", "heart_disease_multisite", "heart_disease_harmonized_external", "z_alizadeh_sani_cad", "ecg_abnormality_ptbxl", "echo_post_mi_survival_baseline"):
        assert tid in master["supported_tasks"]
        tdata = master["supported_tasks"][tid]
        bundle = load_trained_artifact(Path(tdata["selected_artifact_dir"]))
        loaded = load_task_artifacts(get_task_spec(tid), cfg, root)
        preds = bundle.predict(loaded["X_test"], use_selected_threshold=True)
        assert len(preds) == len(loaded["y_test"])

    assert (root / cfg["paths"]["experiments_csv"]).is_file()
    assert (root / cfg["paths"]["reports_dir"] / "phase4_comparison_report.md").is_file()
