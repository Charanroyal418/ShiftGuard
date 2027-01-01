"""Phase 5 complete reliability evaluation pipeline (calibration, uncertainty, OOD, conformal, robustness)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model_evaluation.metrics import compute_binary_metrics
from model_training.task_registry import BlockedTaskError, get_task_spec, list_supported_task_ids
from model_training.trainer import load_phase4_config, load_task_artifacts
from model_training.artifacts import load_trained_artifact
from reliability_experiments.calibration import evaluate_calibration_metrics, fit_and_compare_calibrators
from reliability_experiments.conformal import evaluate_conformal_sets, fit_binary_conformal
from reliability_experiments.inference import save_reliability_artifacts
from reliability_experiments.ood import (
    assess_raw_input_quality,
    assess_ood_threshold_stability,
    evaluate_ood_separation,
    fit_ood_detectors,
)
from reliability_experiments.robustness import reconstruct_raw_test_dataframe, run_robustness_suite
from reliability_experiments.selective_prediction import (
    evaluate_available_subgroups,
    evaluate_policy_ablation_stages,
    select_uncertainty_abstention_threshold,
)
from reliability_experiments.uncertainty import (
    binary_predictive_entropy,
    compute_ensemble_disagreement,
    compute_native_ensemble_uncertainty,
    summarize_uncertainty_distributions,
    train_bootstrap_ensemble,
)
from reliability_experiments.visualizations import (
    plot_calibration_and_confidence,
    plot_ood_analysis,
    plot_policy_ablation,
    plot_robustness_degradation,
    plot_uncertainty_and_risk_coverage,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_phase5_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (PROJECT_ROOT / "configs" / "phase5_reliability.json")
    return json.loads(path.read_text(encoding="utf-8"))


def run_task_reliability(
    task_id: str,
    cfg: dict[str, Any] | None = None,
    mode: str = "quick",
    resume: bool = False,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute complete Phase 5 reliability pipeline for one supported Phase 4 model without touching Phase 4 artifacts."""
    root = root_dir or PROJECT_ROOT
    config = cfg or load_phase5_config(root / "configs" / "phase5_reliability.json")
    p4_cfg = load_phase4_config(root / "configs" / "phase4_training.json")
    spec = get_task_spec(task_id)

    if spec.status in {"blocked_clinical_data_required", "deferred"}:
        raise BlockedTaskError(spec.blocker_details)

    data = load_task_artifacts(spec, p4_cfg, root)
    bundle = load_trained_artifact(root / config["paths"]["saved_models_dir"] / task_id / "selected_model")

    summary_path = root / config["paths"]["reports_dir"] / f"{task_id}_reliability.json"
    if resume and summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing.get("dataset_fingerprint") == data["fingerprint"] and existing.get("mode") == mode:
            return existing

    seed = int(config["random_seed"])
    mode_cfg = config["modes"][mode]
    cal_cfg = config["calibration"]
    ood_cfg = config["ood"]
    sel_cfg = config["selective_prediction"]

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    # Raw model probability/score outputs (Phase 4 model stays completely untouched)
    val_proba = bundle.predict_proba(X_val)
    test_proba = bundle.predict_proba(X_test)
    val_raw_scores = val_proba[:, 1] if val_proba is not None else bundle.decision_score(X_val)
    test_raw_scores = test_proba[:, 1] if test_proba is not None else bundle.decision_score(X_test)

    # 1. Probability calibration (fitted strictly on OOF(train), selected strictly on val)
    cal_res = fit_and_compare_calibrators(
        estimator=bundle.estimator,
        X_train=X_train,
        y_train=y_train,
        val_raw_scores=val_raw_scores,
        y_val=y_val,
        oof_cv_folds=int(cal_cfg["oof_cv_folds"]),
        min_samples_for_isotonic=int(cal_cfg["min_samples_for_isotonic"]),
        n_ece_bins=int(cal_cfg["n_ece_bins"]),
        train_groups=data["train_groups"],
        random_state=seed,
    )
    selected_calibrator = cal_res["selected_calibrator"]
    val_cal_probs = selected_calibrator.predict_positive_proba(val_raw_scores)
    test_cal_probs = selected_calibrator.predict_positive_proba(test_raw_scores)

    test_uncal_cal_metrics = evaluate_calibration_metrics(y_test, test_raw_scores, n_bins=int(cal_cfg["n_ece_bins"]))
    test_cal_metrics = evaluate_calibration_metrics(y_test, test_cal_probs, n_bins=int(cal_cfg["n_ece_bins"]))

    # 2. Uncertainty estimation (+ optional training-only bootstrap ensemble disagreement in full mode)
    val_unc = binary_predictive_entropy(val_cal_probs)
    test_unc = binary_predictive_entropy(test_cal_probs)
    test_unc_summary = summarize_uncertainty_distributions(
        y_test, (test_cal_probs >= bundle.selected_threshold).astype(int), test_cal_probs
    )

    ensemble_info: dict[str, Any] = {"status": "not_ensemble_and_quick_mode", "mean_disagreement_rate": None, "mean_std": None}
    if mode_cfg.get("run_ensemble_disagreement") and int(mode_cfg.get("ensemble_members", 0)) > 1:
        members = train_bootstrap_ensemble(
            bundle.estimator,
            X_train,
            y_train,
            n_members=int(mode_cfg["ensemble_members"]),
            random_state=seed,
            train_groups=data["train_groups"],
        )
        ens_out = compute_ensemble_disagreement(members, X_test)
        ensemble_info = {
            "status": "computed_bootstrap",
            "n_members": len(members),
            "mean_disagreement_rate": round(float(np.mean(ens_out["ensemble_disagreement_rate"])), 4),
            "mean_std": round(float(np.mean(ens_out["ensemble_std"])), 4),
        }
    else:
        native_ens = compute_native_ensemble_uncertainty(bundle.estimator, X_test)
        if native_ens is not None:
            ensemble_info = {
                "status": "computed_native_members",
                "n_members": int(native_ens["n_members"]),
                "mean_disagreement_rate": round(float(np.mean(native_ens["ensemble_disagreement_rate"])), 4),
                "mean_std": round(float(np.mean(native_ens["ensemble_std"])), 4),
            }

    # 3. OOD detection (fitted strictly on X_train, thresholds strictly on X_val)
    ood_detector = fit_ood_detectors(
        task_id=task_id,
        X_train=X_train,
        X_val=X_val,
        feature_names=data["feature_names"],
        maha_quantile=float(ood_cfg["mahalanobis_quantile"]),
        iso_quantile=float(ood_cfg["isolation_forest_quantile"]),
        random_state=seed,
    )
    ood_stability = assess_ood_threshold_stability(
        ood_detector,
        X_val,
        maha_quantile=float(ood_cfg["mahalanobis_quantile"]),
        iso_quantile=float(ood_cfg["isolation_forest_quantile"]),
        random_state=seed,
    )
    id_ood_out = ood_detector.detect(X_test)

    # Synthetic OOD covariate stress benchmark (always labeled SYNTHETIC_SHIFT_STRESS_TEST)
    rng = np.random.default_rng(seed)
    X_syn_ood = X_test + rng.normal(loc=2.5, scale=0.8, size=X_test.shape)
    syn_ood_out = ood_detector.detect(X_syn_ood)
    ood_benchmarks = {
        "validation_threshold_stability": ood_stability,
        "synthetic_covariate_shift": {
            **evaluate_ood_separation(
                id_ood_out["mahalanobis_distance"],
                syn_ood_out["mahalanobis_distance"],
                ood_detector.mahalanobis_threshold,
                shift_label="SYNTHETIC_2.5SD_SHIFT",
            ),
            "isolation_forest": evaluate_ood_separation(
                id_ood_out["isolation_forest_score"],
                syn_ood_out["isolation_forest_score"],
                ood_detector.iso_threshold,
                shift_label="SYNTHETIC_2.5SD_SHIFT_IF",
            ),
            "combined_gate": evaluate_ood_separation(
                id_ood_out["combined_ood_score"],
                syn_ood_out["combined_ood_score"],
                1.0,
                shift_label="SYNTHETIC_2.5SD_SHIFT_COMBINED",
                id_flags=id_ood_out["is_ood_combined"],
                ood_flags=syn_ood_out["is_ood_combined"],
            ),
        },
    }

    # Genuine external OOD evaluation when external cohort is present
    ext_cal_metrics = None
    if data["external_data"] is not None:
        X_ext, y_ext = data["external_data"]
        ext_ood_out = ood_detector.detect(X_ext)
        ood_benchmarks["genuine_external_tehran_cohort"] = {
            **evaluate_ood_separation(
                id_ood_out["mahalanobis_distance"],
                ext_ood_out["mahalanobis_distance"],
                ood_detector.mahalanobis_threshold,
                shift_label="GENUINE_EXTERNAL_TEHRAN_OOD",
            ),
            "isolation_forest": evaluate_ood_separation(
                id_ood_out["isolation_forest_score"],
                ext_ood_out["isolation_forest_score"],
                ood_detector.iso_threshold,
                shift_label="GENUINE_EXTERNAL_TEHRAN_OOD_IF",
            ),
            "combined_gate": evaluate_ood_separation(
                id_ood_out["combined_ood_score"],
                ext_ood_out["combined_ood_score"],
                1.0,
                shift_label="GENUINE_EXTERNAL_TEHRAN_OOD_COMBINED",
                id_flags=id_ood_out["is_ood_combined"],
                ood_flags=ext_ood_out["is_ood_combined"],
            ),
        }
        ext_raw_s = bundle.predict_proba(X_ext)[:, 1]
        ext_cal_p = selected_calibrator.predict_positive_proba(ext_raw_s)
        ext_cal_metrics = {
            "uncalibrated": evaluate_calibration_metrics(y_ext, ext_raw_s, n_bins=int(cal_cfg["n_ece_bins"])),
            "calibrated": evaluate_calibration_metrics(y_ext, ext_cal_p, n_bins=int(cal_cfg["n_ece_bins"])),
        }

    # 5 (order adjusted cleanly so conformal can report accepted vs abstained interaction too):
    # Reconstruct exact raw held-out test dataframe & selective prediction threshold strictly from validation
    sel_policy_res = select_uncertainty_abstention_threshold(
        y_val,
        val_cal_probs,
        decision_threshold=bundle.selected_threshold,
        min_target_coverage=float(sel_cfg["min_target_coverage"]),
        n_points=int(sel_cfg["entropy_grid_points"]),
    )
    chosen_ent_thr = float(sel_policy_res["entropy_threshold_norm"])

    raw_test_df = reconstruct_raw_test_dataframe(
        task_id, data["raw_input_columns"], X_test, bundle.preprocessor, root_dir=root
    )
    if raw_test_df is not None:
        qual_eval = assess_raw_input_quality(
            raw_test_df,
            data["raw_input_columns"],
            task_id=task_id,
            max_missing_fraction=float(sel_cfg["max_missing_fraction_allowed"]),
            max_ecg_noise_flags=int(sel_cfg["max_ecg_noise_flags_allowed"]),
        )
        qual_pass = np.array([q["input_quality_status"] == "PASS" for q in qual_eval], dtype=bool)
    else:
        qual_pass = np.ones(len(y_test), dtype=bool)

    combined_accept = (
        (test_unc["entropy_norm"] <= chosen_ent_thr) & (~id_ood_out["is_ood_combined"]) & qual_pass
    )

    # 4. Split Conformal Prediction (using validation split not used to train base model)
    conf_cfg = config["conformal"]
    conformal_cal = fit_binary_conformal(
        y_val,
        val_cal_probs,
        alpha=float(conf_cfg["alpha"]),
        min_samples=int(conf_cfg["min_calibration_samples"]),
    )
    conformal_eval = None
    if conformal_cal is not None:
        conformal_eval = {"id_test": evaluate_conformal_sets(conformal_cal, y_test, test_cal_probs, accepted_mask=combined_accept)}
        if data["external_data"] is not None:
            X_ext, y_ext = data["external_data"]
            ext_cal_p = selected_calibrator.predict_positive_proba(bundle.predict_proba(X_ext)[:, 1])
            conformal_eval["genuine_external_shift"] = evaluate_conformal_sets(conformal_cal, y_ext, ext_cal_p)
    else:
        conformal_eval = {
            "status": "deferred_insufficient_calibration_samples",
            "n_val": int(len(y_val)),
            "min_required": int(conf_cfg["min_calibration_samples"]),
        }

    # 6. Five-stage reliability ablation on previously evaluated test set (explicitly disclosed!)
    ablation = evaluate_policy_ablation_stages(
        y_eval=y_test,
        raw_probs=test_raw_scores,
        calibrated_probs=test_cal_probs,
        decision_threshold=bundle.selected_threshold,
        entropy_threshold_norm=chosen_ent_thr,
        ood_flags=id_ood_out["is_ood_combined"],
        quality_pass_flags=qual_pass,
        n_ece_bins=int(cal_cfg["n_ece_bins"]),
    )

    subgroups = evaluate_available_subgroups(
        task_id, raw_test_df, y_test, test_cal_probs, bundle.selected_threshold, combined_accept
    )

    # 7. Controlled robustness stress tests
    robustness_rows: list[dict[str, Any]] = []
    if raw_test_df is not None:
        robustness_rows = run_robustness_suite(
            task_id=task_id,
            raw_test_df=raw_test_df,
            y_test=y_test,
            raw_input_columns=data["raw_input_columns"],
            bundle=bundle,
            calibrator=selected_calibrator,
            ood_detector=ood_detector,
            entropy_threshold=chosen_ent_thr,
            mode_cfg=mode_cfg,
            raw_numeric_cols=data["schema_info"].get("numeric_columns"),
            raw_categorical_cols=data["schema_info"].get("categorical_columns"),
            random_state=seed,
        )

    # 8. Save Phase 5 artifacts (without touching Phase 4 artifacts!)
    policy_config = {
        "policy_version": config["policy_version"],
        "task_id": task_id,
        "model_version": bundle.model_version,
        "decision_threshold": bundle.selected_threshold,
        "calibration_method": cal_res["selected_method"],
        "entropy_threshold_norm": chosen_ent_thr,
        "ood_mahalanobis_threshold": ood_detector.mahalanobis_threshold,
        "ood_isolation_forest_threshold": ood_detector.iso_threshold,
        "max_missing_fraction_allowed": float(sel_cfg["max_missing_fraction_allowed"]),
        "max_ecg_noise_flags_allowed": int(sel_cfg["max_ecg_noise_flags_allowed"]),
        "selection_rationale": sel_policy_res["selection_rationale"],
        "random_seed": seed,
    }
    rel_dir = root / config["paths"]["saved_models_dir"] / task_id / "reliability"
    save_reliability_artifacts(rel_dir, selected_calibrator, ood_detector, conformal_cal, policy_config)

    # 9. Generate publication-quality plots strictly from actual outputs
    plots_dir = root / config["paths"]["plots_dir"]
    ood_key = "genuine_external_tehran_cohort" if "genuine_external_tehran_cohort" in ood_benchmarks else "synthetic_covariate_shift"
    ood_scores_for_plot = (
        ood_detector.detect(data["external_data"][0])["mahalanobis_distance"]
        if ood_key == "genuine_external_tehran_cohort" and data["external_data"] is not None
        else syn_ood_out["mahalanobis_distance"]
    )
    plots = {
        "calibration_and_confidence": plot_calibration_and_confidence(
            task_id,
            test_uncal_cal_metrics,
            test_cal_metrics,
            cal_res["selected_method"],
            test_raw_scores,
            test_cal_probs,
            plots_dir / f"{task_id}_calibration.png",
        ),
        "uncertainty_and_risk_coverage": plot_uncertainty_and_risk_coverage(
            task_id,
            y_test,
            test_cal_probs,
            bundle.selected_threshold,
            test_unc["entropy_norm"],
            chosen_ent_thr,
            sel_policy_res["validation_risk_coverage_curve"],
            plots_dir / f"{task_id}_uncertainty_risk_coverage.png",
        ),
        "ood_analysis": plot_ood_analysis(
            task_id,
            id_ood_out["mahalanobis_distance"],
            ood_scores_for_plot,
            ood_detector.mahalanobis_threshold,
            ood_benchmarks[ood_key]["shift_label"],
            plots_dir / f"{task_id}_ood.png",
        ),
        "policy_ablation": plot_policy_ablation(
            task_id, ablation, plots_dir / f"{task_id}_policy_ablation.png"
        ),
    }
    if robustness_rows:
        plots["robustness_degradation"] = plot_robustness_degradation(
            task_id, robustness_rows, plots_dir / f"{task_id}_robustness.png"
        )

    report_obj = {
        "experiment_id": f"REL-{uuid.uuid4().hex[:8].upper()}",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task_id": task_id,
        "mode": mode,
        "model_name": bundle.model_name,
        "model_version": bundle.model_version,
        "dataset_fingerprint": data["fingerprint"],
        "evaluation_protocol_disclosure": (
            "Calibrators fitted on OOF(train); OOD/abstention thresholds tuned strictly on validation; "
            "final reliability stages evaluated as exploratory assessment on previously evaluated Phase 4 test split"
            + (" plus fresh external Tehran cohort." if data["external_data"] is not None else ".")
        ),
        "calibration": {
            "selected_method": cal_res["selected_method"],
            "validation_comparison": cal_res["validation_comparison"],
            "test_before_uncalibrated": test_uncal_cal_metrics,
            "test_after_selected": test_cal_metrics,
            "external_cohort": ext_cal_metrics,
        },
        "uncertainty": {
            "test_entropy_summary": test_unc_summary,
            "ensemble_disagreement": ensemble_info,
        },
        "ood_detection": ood_benchmarks,
        "conformal_prediction": conformal_eval,
        "selective_prediction_validation": sel_policy_res,
        "policy_ablation_test": ablation,
        "subgroup_analysis": subgroups,
        "robustness_stress_tests": robustness_rows,
        "policy_config": policy_config,
        "saved_reliability_dir": str(rel_dir),
        "plots": plots,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(report_obj, indent=2), encoding="utf-8")
    return report_obj


def run_all_phase5_reliability(
    cfg: dict[str, Any] | None = None,
    mode: str = "quick",
    resume: bool = False,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 5 across all supported tasks, record blocked/deferred status, and write master report."""
    root = root_dir or PROJECT_ROOT
    config = cfg or load_phase5_config(root / "configs" / "phase5_reliability.json")

    supported_results: dict[str, Any] = {}
    for tid in list_supported_task_ids(include_exploratory=True):
        print(f"=== Running Phase 5 Reliability: {tid} (mode={mode}) ===", flush=True)
        supported_results[tid] = run_task_reliability(tid, cfg=config, mode=mode, resume=resume, root_dir=root)

    blocked = {}
    for tid in ("acute_mi_vs_panic_attack", "echonet_dynamic_lvef"):
        spec = get_task_spec(tid)
        blocked[tid] = {"status": spec.status, "reason": spec.blocker_details}

    master = {
        "phase": 5,
        "mode": mode,
        "policy_version": config["policy_version"],
        "supported_tasks": supported_results,
        "blocked_or_deferred_tasks": blocked,
    }
    reports_dir = root / config["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "phase5_reliability_report.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    write_phase5_markdown_report(master, reports_dir / "phase5_reliability_report.md")
    return master


def write_phase5_markdown_report(master: dict[str, Any], out_path: Path) -> Path:
    """Create readable Phase 5 Markdown summary strictly from actual experimental JSON."""
    lines = [
        "# ShiftGuard Phase 5 — Model Reliability & Selective Prediction Report",
        "",
        f"- **Mode:** `{master.get('mode')}` | **Policy Version:** `{master.get('policy_version')}`",
        "- **Disclosure:** Calibrators fitted on OOF(train); OOD/abstention thresholds tuned strictly on validation; `test` outcomes are exploratory evaluation on the previously evaluated Phase 4 test split.",
        "",
        "## 1. Calibration Comparison (Test Before vs. After Selected Method)",
        "",
        "| Task | Model | Selected Calibrator | Uncal Brier | Cal Brier | Uncal ECE | Cal ECE | Uncal LogLoss | Cal LogLoss |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tid, tdata in master.get("supported_tasks", {}).items():
        c = tdata["calibration"]
        b4 = c["test_before_uncalibrated"]
        af = c["test_after_selected"]
        lines.append(
            f"| `{tid}` | `{tdata['model_name']}` | `{c['selected_method']}` | "
            f"{b4['brier_score']} | {af['brier_score']} | {b4['ece_positive_class']} | {af['ece_positive_class']} | "
            f"{b4['log_loss']} | {af['log_loss']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Policy Ablation Summary (Baseline vs. Combined Reliability Policy)",
            "",
            "| Task | Baseline Acc Risk | Combined Policy Coverage | Combined Balanced Acc | Combined Error Risk | Conformal Cov (90% Target) | OOD AUROC |",
            "| :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for tid, tdata in master.get("supported_tasks", {}).items():
        ab = tdata["policy_ablation_test"]
        s1 = ab["stage_1_uncalibrated_baseline"]
        s5 = ab["stage_5_combined_policy"]
        conf = tdata["conformal_prediction"]
        conf_str = (
            f"{conf['id_test']['empirical_coverage']} (size={conf['id_test']['avg_set_size']})"
            if isinstance(conf, dict) and "id_test" in conf
            else conf.get("status", "N/A")
        )
        ood_dict = tdata["ood_detection"]
        ood_key = "genuine_external_tehran_cohort" if "genuine_external_tehran_cohort" in ood_dict else "synthetic_covariate_shift"
        ood_str = f"{ood_dict[ood_key]['auroc']} ({ood_dict[ood_key]['shift_label']})"
        lines.append(
            f"| `{tid}` | {s1['selective_risk_error']} | {s5['coverage']} | {s5['balanced_accuracy']} | "
            f"{s5['selective_risk_error']} | {conf_str} | {ood_str} |"
        )

    lines.extend(["", "## 3. Blocked & Deferred Tasks", ""])
    for tid, binfo in master.get("blocked_or_deferred_tasks", {}).items():
        lines.append(f"- **`{tid}`** (`{binfo['status']}`): {binfo['reason']}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
