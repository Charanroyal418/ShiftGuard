"""Tests verifying leakage-free clinical feature transforms, Saerens EM adaptation, and optimization pipeline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from model_optimization.audit import capture_baseline_snapshot
from model_optimization.feature_transforms import ClinicalInteractionTransform, CollinearAndArtifactPruner
from model_optimization.forensics import _continuous_coral_align, _coral_align, _unsupervised_domain_weights
from model_optimization.optimizer import _evaluate_cv_stability, load_optimization_config, run_complete_optimization
from model_optimization.ptbxl_waveform import (
    inspect_compute_environment,
    parse_wfdb_hea_and_dat,
    preprocess_ecg_signal,
)
from model_optimization.saerens_adaptation import saerens_em_prior_adapt
from tests.test_phase4_training import _make_synthetic_bundle


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_wfdb_parser_variable_length_and_coral_alignment() -> None:
    env = inspect_compute_environment(PROJECT_ROOT)
    assert env["cpu_logical_cores"] >= 1
    assert "torch" in env["packages"]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        hea_p = tmp / "rec.hea"
        dat_p = tmp / "rec.dat"
        n_samples, n_leads = 750, 12
        hea_lines = [f"rec {n_leads} 100 {n_samples}"]
        for idx in range(n_leads):
            hea_lines.append(f"rec.dat 16 1000/mV 16 0 0 0 0 lead_{idx}")
        hea_p.write_text("\n".join(hea_lines) + "\n", encoding="utf-8")
        rng = np.random.default_rng(42)
        raw_i16 = rng.integers(-500, 500, size=(n_samples, n_leads), dtype="<i2")
        dat_p.write_bytes(raw_i16.tobytes())

        parsed = parse_wfdb_hea_and_dat(hea_p, dat_p, target_len=1000)
        assert parsed.shape == (12, 1000)
        assert np.all(parsed[:, 750:] == 0.0)
        proc = preprocess_ecg_signal(parsed)
        assert proc.shape == (12, 1000)
        assert np.isfinite(proc.astype(np.float32)).all()

    # CORAL alignment zero-target-labels sanity check
    rng = np.random.default_rng(7)
    X_src = rng.normal(loc=0.0, scale=1.0, size=(60, 4))
    X_tgt = rng.normal(loc=3.0, scale=2.0, size=(50, 4))
    X_aligned = _coral_align(X_src, X_tgt)
    assert X_aligned.shape == X_src.shape
    assert np.allclose(np.mean(X_aligned, axis=0), np.mean(X_tgt, axis=0), atol=1e-5)

    # Continuous-only CORAL keeps binary columns untouched & importance weights stay strictly positive/bounded
    X_bin_src = np.column_stack([X_src[:, :2], rng.integers(0, 2, size=(60, 2))])
    X_bin_tgt = np.column_stack([X_tgt[:, :2], rng.integers(0, 2, size=(50, 2))])
    X_cc = _continuous_coral_align(X_bin_src, X_bin_tgt, continuous_indices=(0, 1))
    assert np.array_equal(X_cc[:, 2:], X_bin_src[:, 2:])
    assert np.allclose(np.mean(X_cc[:, :2], axis=0), np.mean(X_bin_tgt[:, :2], axis=0), atol=1e-5)
    weights = _unsupervised_domain_weights(X_bin_src, X_bin_tgt, seed=42)
    assert weights.shape == (60,)
    assert np.all((weights >= 0.30) & (weights <= 3.50))


def test_clinical_interaction_and_collinear_pruner_no_leakage() -> None:
    rng = np.random.default_rng(42)
    fnames = ["num__age", "num__oldpeak", "num__missingindicator_fbs", "cat__cp_4.0", "cat__exang_1.0"]
    X_tr = rng.normal(size=(40, 5))
    # Inject exact collinear copy & constant col inside test perturbations
    X_tr[:, 1] = X_tr[:, 0] * 1.0  # Collinear pair
    X_te = rng.normal(size=(15, 5))
    X_te[:, 2] = 999.0  # Perturbed test missing indicator

    inter = ClinicalInteractionTransform("heart_disease_cleveland", fnames, enabled=True).fit(X_tr)
    X_tr_i = inter.transform(X_tr)
    X_te_i = inter.transform(X_te)
    assert X_tr_i.shape[1] > X_tr.shape[1]
    assert X_tr_i.shape[1] == X_te_i.shape[1]

    pruner = CollinearAndArtifactPruner(fnames, corr_threshold=0.95, drop_missing_indicators=True).fit(X_tr)
    X_tr_p = pruner.transform(X_tr)
    X_te_p = pruner.transform(X_te)
    # Missing indicator (index 2) and exact duplicate (index 1) must both be dropped using train stats ONLY
    assert X_tr_p.shape[1] == 3
    assert X_te_p.shape[1] == 3
    assert not np.any(X_te_p == 999.0)


def test_saerens_em_prior_adaptation_uses_zero_target_labels() -> None:
    rng = np.random.default_rng(42)
    # Simulate unlabeled target probabilities shifted toward higher positive rate (~75%) vs source 0.50
    probs_target = np.concatenate([rng.uniform(0.10, 0.35, size=50), rng.uniform(0.68, 0.92, size=150)])
    adapted, pi_est = saerens_em_prior_adapt(probs_target, source_prior_pos=0.50)
    assert 0.60 < pi_est < 0.95
    assert adapted.shape == probs_target.shape
    assert np.all((adapted > 0.0) & (adapted < 1.0))


def test_cv_stability_and_real_optimization_outputs_if_present() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 4))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    splits = [(np.arange(0, 40), np.arange(40, 60)), (np.arange(20, 60), np.arange(0, 20))]
    mean_a, std_a, mean_b, std_b = _evaluate_cv_stability(LogisticRegression(), X, y, splits)
    assert 0.0 <= mean_a <= 1.0 and std_a >= 0.0
    assert 0.0 <= mean_b <= 1.0 and std_b >= 0.0

    # Check generated optimization reports if already executed
    comp_p = PROJECT_ROOT / "reports" / "optimization" / "before_after_comparison.json"
    if comp_p.is_file():
        comp = json.loads(comp_p.read_text(encoding="utf-8"))
        assert len(comp["comparison_rows"]) == 6
        assert (PROJECT_ROOT / "reports" / "optimization" / "data_quality_and_baseline_audit.json").is_file()
        assert (PROJECT_ROOT / "reports" / "optimization" / "optimization_experiments.csv").is_file()
