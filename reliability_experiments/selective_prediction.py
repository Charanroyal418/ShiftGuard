"""Phase 5 selective prediction, risk-coverage optimization, policy ablation, and subgroup audits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from model_evaluation.metrics import compute_binary_metrics
from reliability_experiments.calibration import evaluate_calibration_metrics
from reliability_experiments.uncertainty import binary_predictive_entropy


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    decision_threshold: float,
    n_points: int = 25,
) -> list[dict[str, Any]]:
    """Evaluate selective accuracy, error risk, sensitivity, specificity across entropy thresholds."""
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    preds = (p >= decision_threshold).astype(int)
    ent = binary_predictive_entropy(p)["entropy_norm"]

    candidate_thresholds = np.unique(np.concatenate([np.quantile(ent, np.linspace(0.20, 1.0, n_points)), [1.0]]))
    curve: list[dict[str, Any]] = []
    for thr in candidate_thresholds:
        accepted = ent <= float(thr)
        cov = float(accepted.mean())
        abst_rate = 1.0 - cov
        if not accepted.any():
            continue
        acc_yt = yt[accepted]
        acc_yp = preds[accepted]
        err_rate = float((acc_yt != acc_yp).mean())
        m = compute_binary_metrics(acc_yt, acc_yp, p[accepted])
        curve.append(
            {
                "entropy_threshold": round(float(thr), 6),
                "coverage": round(cov, 4),
                "abstention_rate": round(abst_rate, 4),
                "accepted_count": int(accepted.sum()),
                "selective_risk_error": round(err_rate, 4),
                "selective_accuracy": round(1.0 - err_rate, 4),
                "selective_sensitivity": m["recall_sensitivity"],
                "selective_specificity": m["specificity"],
                "abstention_rate_class_0": round(float((~accepted[yt == 0]).mean()), 4) if (yt == 0).any() else None,
                "abstention_rate_class_1": round(float((~accepted[yt == 1]).mean()), 4) if (yt == 1).any() else None,
            }
        )
    return curve


def select_uncertainty_abstention_threshold(
    y_val: np.ndarray,
    val_calibrated_probs: np.ndarray,
    decision_threshold: float,
    min_target_coverage: float = 0.60,
    n_points: int = 25,
) -> dict[str, Any]:
    """Select an interpretable entropy threshold STRICTLY on validation data without coverage collapse."""
    curve = compute_risk_coverage_curve(y_val, val_calibrated_probs, decision_threshold, n_points=n_points)
    full_cov_row = max(curve, key=lambda r: r["coverage"])
    base_risk = full_cov_row["selective_risk_error"]

    feasible = [r for r in curve if r["coverage"] >= min_target_coverage]
    if not feasible:
        feasible = [full_cov_row]

    # Prefer threshold reducing selective risk over baseline while retaining strong coverage;
    # fallback to ~85% coverage knee if accuracy is identical across candidates.
    improvements = [r for r in feasible if r["selective_risk_error"] < base_risk and r["coverage"] < 1.0]
    if improvements:
        chosen = min(improvements, key=lambda r: (r["selective_risk_error"], -r["coverage"]))
        rationale = (
            f"Validation selective risk reduced from {base_risk:.4f} to {chosen['selective_risk_error']:.4f} "
            f"at {chosen['coverage']*100:.1f}% coverage (min_target_coverage={min_target_coverage:.2f})."
        )
    else:
        chosen = min(feasible, key=lambda r: (r["selective_risk_error"], abs(r["coverage"] - 0.85)))
        rationale = (
            f"Selected knee at coverage={chosen['coverage']*100:.1f}% (risk={chosen['selective_risk_error']:.4f}) "
            f"subject to coverage >= {min_target_coverage:.2f}."
        )

    return {
        "entropy_threshold_norm": chosen["entropy_threshold"],
        "selection_rationale": rationale,
        "validation_selected_operating_point": chosen,
        "validation_full_coverage_baseline": full_cov_row,
        "validation_risk_coverage_curve": curve,
    }


def evaluate_policy_ablation_stages(
    y_eval: np.ndarray,
    raw_probs: np.ndarray,
    calibrated_probs: np.ndarray,
    decision_threshold: float,
    entropy_threshold_norm: float,
    ood_flags: np.ndarray,
    quality_pass_flags: np.ndarray,
    n_ece_bins: int = 10,
) -> dict[str, Any]:
    """Compare all 5 required reliability stages on held-out split without modifying thresholds."""
    yt = np.asarray(y_eval, dtype=int)
    rp = np.asarray(raw_probs, dtype=float)
    cp = np.asarray(calibrated_probs, dtype=float)
    ent = binary_predictive_entropy(cp)["entropy_norm"]

    def _summarize_stage(name: str, probs: np.ndarray, accepted_mask: np.ndarray) -> dict[str, Any]:
        cov = float(accepted_mask.mean())
        preds = (probs >= decision_threshold).astype(int)
        cal_m = evaluate_calibration_metrics(yt[accepted_mask], probs[accepted_mask], n_bins=n_ece_bins) if accepted_mask.any() else None
        cls_m = compute_binary_metrics(yt[accepted_mask], preds[accepted_mask], probs[accepted_mask]) if accepted_mask.any() else None
        err = float((yt[accepted_mask] != preds[accepted_mask]).mean()) if accepted_mask.any() else None
        return {
            "stage": name,
            "coverage": round(cov, 4),
            "abstention_rate": round(1.0 - cov, 4),
            "accepted_count": int(accepted_mask.sum()),
            "selective_risk_error": round(err, 4) if err is not None else None,
            "roc_auc": cls_m["roc_auc"] if cls_m else None,
            "balanced_accuracy": cls_m["balanced_accuracy"] if cls_m else None,
            "sensitivity": cls_m["recall_sensitivity"] if cls_m else None,
            "specificity": cls_m["specificity"] if cls_m else None,
            "brier_score": cal_m["brier_score"] if cal_m else None,
            "ece_positive_class": cal_m["ece_positive_class"] if cal_m else None,
            "abstention_class_0": round(float((~accepted_mask[yt == 0]).mean()), 4) if (yt == 0).any() else None,
            "abstention_class_1": round(float((~accepted_mask[yt == 1]).mean()), 4) if (yt == 1).any() else None,
        }

    all_true = np.ones(len(yt), dtype=bool)
    unc_accept = ent <= entropy_threshold_norm
    ood_accept = ~np.asarray(ood_flags, dtype=bool)
    qual_accept = np.asarray(quality_pass_flags, dtype=bool)
    combined_accept = unc_accept & ood_accept & qual_accept

    return {
        "stage_1_uncalibrated_baseline": _summarize_stage("1. Original Uncalibrated Model", rp, all_true),
        "stage_2_calibrated_only": _summarize_stage("2. Calibrated Probabilities", cp, all_true),
        "stage_3_uncertainty_abstention": _summarize_stage("3. Uncertainty-Based Abstention", cp, unc_accept),
        "stage_4_ood_gate": _summarize_stage("4. OOD Detection Gate", cp, ood_accept),
        "stage_5_combined_policy": _summarize_stage("5. Combined Reliability Policy", cp, combined_accept),
    }


def evaluate_available_subgroups(
    task_id: str,
    raw_df: pd.DataFrame | None,
    y_eval: np.ndarray,
    calibrated_probs: np.ndarray,
    decision_threshold: float,
    accepted_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute subgroup metrics and abstention rates strictly on observed metadata columns."""
    if raw_df is None or len(raw_df) != len(y_eval):
        return {"supported": False, "note": "Raw subgroup columns unavailable for this view."}

    yt = np.asarray(y_eval, dtype=int)
    cp = np.asarray(calibrated_probs, dtype=float)
    preds = (cp >= decision_threshold).astype(int)
    df = raw_df.reset_index(drop=True)
    reports: dict[str, list[dict[str, Any]]] = {}

    def _eval_mask(label: str, mask: np.ndarray) -> dict[str, Any]:
        n_grp = int(mask.sum())
        if n_grp == 0:
            return {"subgroup": label, "n_total": 0}
        acc_g = mask & accepted_mask
        cov_g = float(acc_g.sum() / n_grp)
        m = compute_binary_metrics(yt[acc_g], preds[acc_g], cp[acc_g]) if acc_g.sum() >= 2 else None
        return {
            "subgroup": label,
            "n_total": n_grp,
            "n_accepted": int(acc_g.sum()),
            "coverage": round(cov_g, 4),
            "abstention_rate": round(1.0 - cov_g, 4),
            "balanced_accuracy_accepted": m["balanced_accuracy"] if m else None,
            "roc_auc_accepted": m["roc_auc"] if m else None,
            "low_sample_caution": n_grp < 20,
        }

    # Age bands (where present)
    for age_col in ("age", "Age", "age_at_heart_attack"):
        if age_col in df.columns:
            ages = pd.to_numeric(df[age_col], errors="coerce")
            reports["age_group"] = [
                _eval_mask("<55 years", (ages < 55).to_numpy()),
                _eval_mask("55-69 years", ((ages >= 55) & (ages < 70)).to_numpy()),
                _eval_mask(">=70 years", (ages >= 70).to_numpy()),
            ]
            break

    # Sex subgroup (where present)
    for sex_col in ("sex", "Sex"):
        if sex_col in df.columns:
            s = df[sex_col].astype(str).str.strip().str.lower()
            male_m = s.isin(["1", "1.0", "male", "m"]).to_numpy()
            fem_m = s.isin(["0", "0.0", "female", "fmale", "f"]).to_numpy()
            reports["sex"] = [
                _eval_mask("female_encoded_0", fem_m),
                _eval_mask("male_encoded_1", male_m),
            ]
            break

    # ECG signal quality subgroup for PTB-XL
    if "ecg" in task_id.lower() and "flag_baseline_drift" in df.columns:
        noise_sum = (
            df[["flag_baseline_drift", "flag_static_noise", "flag_burst_noise", "flag_electrodes_problems"]]
            .fillna(0)
            .sum(axis=1)
        )
        reports["ecg_signal_quality"] = [
            _eval_mask("clean_no_noise_flags", (noise_sum == 0).to_numpy()),
            _eval_mask("noise_flagged_ecg", (noise_sum > 0).to_numpy()),
        ]

    # Class distribution subgroups
    reports["ground_truth_class"] = [
        _eval_mask("class_0_negative", yt == 0),
        _eval_mask("class_1_positive", yt == 1),
    ]
    return {"supported": True, "subgroups": reports}
