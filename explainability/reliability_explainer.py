"""Phase 6 explanations for Phase 5 reliability, uncertainty, calibration, OOD, and abstention decisions."""

from __future__ import annotations

from typing import Any


RELIABILITY_SCORE_DEFINITIONS: dict[str, dict[str, Any]] = {
    "raw_score": {
        "definition": "Unadjusted probability or margin emitted directly by the Phase 4 trained estimator.",
        "range": "[0.0, 1.0] for probability models (unbounded margin for decision_function).",
        "direction": "Higher values shift the model toward positive class 1.",
        "limitations": "Raw ML outputs are often over- or under-confident and cannot be interpreted as clinical risk.",
    },
    "calibrated_probability": {
        "definition": "Post-hoc calibrated positive-class probability fitted exclusively on out-of-fold training scores.",
        "range": "[0.0, 1.0]",
        "direction": "Approximates empirical event frequency in the in-distribution reference cohort.",
        "limitations": "Not calibrated under hospital or population distribution shift; never means a patient is medically safe.",
    },
    "predictive_entropy_norm": {
        "definition": "Normalized Shannon entropy H(p)/ln(2) where H(p) = -p log(p) - (1-p) log(1-p).",
        "range": "[0.0, 1.0]",
        "direction": "Higher values indicate greater predictive uncertainty (1.0 at p=0.50).",
        "limitations": "Measures probability ambiguity near the boundary; can remain deceptively low on unfamiliar OOD inputs.",
    },
    "probability_margin": {
        "definition": "Absolute gap |2p - 1| between the top two predicted class probabilities.",
        "range": "[0.0, 1.0]",
        "direction": "Lower margin corresponds to higher predictive uncertainty.",
        "limitations": "Depends on calibration quality; uninformative when input is out-of-distribution.",
    },
    "ensemble_disagreement": {
        "definition": "Fraction of bootstrap-trained ensemble members disagreeing on predicted class label.",
        "range": "[0.0, 0.5] (binary)",
        "direction": "Higher values indicate structural sensitivity across resampled training folds.",
        "limitations": "Available only when full bootstrap ensemble mode was executed; omitted in quick inference.",
    },
    "ood_mahalanobis_distance": {
        "definition": "Regularized Ledoit-Wolf Mahalanobis distance from the training feature distribution centroid.",
        "range": "[0.0, +inf)",
        "direction": "Higher values indicate stronger departure from the multivariate training distribution.",
        "limitations": "Assumes roughly elliptical standardized structure; flags unfamiliar records rather than medical correctness.",
    },
    "input_quality_status": {
        "definition": "Deterministic schema, missingness fraction, physiological bounds, and ECG noise-flag assessment.",
        "range": "PASS | FLAGGED | INVALID | INVALID_SCHEMA",
        "direction": "PASS indicates all schema and plausibility checks succeeded.",
        "limitations": "Rule-based plausibility screening does not verify laboratory instrument accuracy.",
    },
    "conformal_prediction_set": {
        "definition": "Split-conformal set prediction targeting 90% marginal coverage calibrated on validation.",
        "range": "Subset of {0, 1}: [], [0], [1], or [0, 1]",
        "direction": "[0, 1] indicates both classes remain plausible at alpha=0.10.",
        "limitations": "Finite-sample guarantee assumes exchangeability with validation and breaks under population shift.",
    },
}


def explain_reliability_decision(
    reliability_result: dict[str, Any],
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate Phase 5 ReliabilityEngine output + thresholds into structured explanations."""
    pol = policy or {}
    status = reliability_result.get("prediction_status", "UNKNOWN")
    reasons = list(reliability_result.get("abstention_reasons") or [])
    policy_version = reliability_result.get("policy_version") or pol.get("policy_version")

    details: list[dict[str, Any]] = []
    next_steps: list[str] = []

    ent_val = reliability_result.get("uncertainty_score")
    ent_thr = pol.get("entropy_threshold_norm")
    ood_val = reliability_result.get("ood_score")
    ood_thr = pol.get("ood_mahalanobis_threshold")

    if status == "UNSUPPORTED_TASK":
        for code in reasons or ["TASK_NOT_SUPPORTED"]:
            details.append(
                {
                    "reason_code": code,
                    "measured_score": None,
                    "threshold": None,
                    "comparison": "task_not_supported",
                    "explanation": reliability_result.get("detail")
                    or "The requested task is blocked or unsupported because required clinically adjudicated data is unavailable.",
                }
            )
        next_steps.append("Do not use ShiftGuard to assess acute chest pain or panic attack vs. heart attack; seek qualified clinical evaluation.")

    elif status == "INVALID_INPUT":
        for code in reasons:
            details.append(
                {
                    "reason_code": code,
                    "measured_score": reliability_result.get("input_quality_status"),
                    "threshold": f"max_missing_fraction <= {pol.get('max_missing_fraction_allowed', 0.35)}",
                    "comparison": "failed_input_validation",
                    "explanation": reliability_result.get("detail")
                    or f"Input triggered validation check '{code}' and was withheld prior to prediction.",
                }
            )
        next_steps.append("Supply all required schema columns with valid numerical units and verify input encoding.")

    else:
        # Compare uncertainty and OOD gates explicitly using real policy thresholds
        if ent_val is not None and ent_thr is not None:
            passed_ent = float(ent_val) <= float(ent_thr)
            details.append(
                {
                    "reason_code": "HIGH_UNCERTAINTY" if not passed_ent else "UNCERTAINTY_WITHIN_THRESHOLD",
                    "measured_score": round(float(ent_val), 6),
                    "threshold": round(float(ent_thr), 6),
                    "comparison": "PASS (score <= threshold)" if passed_ent else "ABSTAIN (score > threshold)",
                    "explanation": (
                        f"Normalized predictive entropy ({ent_val:.4f}) is within the validation research threshold ({ent_thr:.4f})."
                        if passed_ent
                        else f"Normalized predictive entropy ({ent_val:.4f}) exceeded the validation research threshold ({ent_thr:.4f})."
                    ),
                }
            )

        if ood_val is not None and ood_thr is not None:
            passed_ood = float(ood_val) <= float(ood_thr)
            details.append(
                {
                    "reason_code": "OOD_DETECTED" if not passed_ood else "IN_DISTRIBUTION_WITHIN_THRESHOLD",
                    "measured_score": round(float(ood_val), 6),
                    "threshold": round(float(ood_thr), 6),
                    "comparison": "PASS (distance <= threshold)" if passed_ood else "ABSTAIN (distance > threshold)",
                    "explanation": (
                        f"Mahalanobis distance ({ood_val:.3f}) is within the validation 95th-percentile threshold ({ood_thr:.3f})."
                        if passed_ood
                        else f"Mahalanobis distance ({ood_val:.3f}) exceeded the validation OOD threshold ({ood_thr:.3f})."
                    ),
                }
            )

        for code in reasons:
            if code in {"MISSING_REQUIRED_FEATURES", "LOW_SIGNAL_QUALITY"}:
                details.append(
                    {
                        "reason_code": code,
                        "measured_score": reliability_result.get("input_quality_status"),
                        "threshold": pol.get("max_ecg_noise_flags_allowed") if code == "LOW_SIGNAL_QUALITY" else pol.get("max_missing_fraction_allowed"),
                        "comparison": "ABSTAIN",
                        "explanation": f"Input quality gate raised '{code}' based on missingness or ECG noise flags.",
                    }
                )

        if status == "ABSTAINED":
            next_steps.append("Prediction withheld; review input completeness, cohort similarity, and conduct standard domain evaluation.")
        elif status == "ACCEPTED":
            next_steps.append("Passed configured research checks only; interpret outputs alongside independent domain review.")

    cal_p = reliability_result.get("calibrated_probability")
    margin = round(abs(2.0 * float(cal_p) - 1.0), 6) if cal_p is not None else None

    score_glossary = {
        "raw_score": {"value": reliability_result.get("raw_score"), "available": reliability_result.get("raw_score") is not None, **RELIABILITY_SCORE_DEFINITIONS["raw_score"]},
        "calibrated_probability": {"value": cal_p, "available": cal_p is not None, **RELIABILITY_SCORE_DEFINITIONS["calibrated_probability"]},
        "predictive_entropy_norm": {"value": ent_val, "available": ent_val is not None, **RELIABILITY_SCORE_DEFINITIONS["predictive_entropy_norm"]},
        "probability_margin": {"value": margin, "available": margin is not None, **RELIABILITY_SCORE_DEFINITIONS["probability_margin"]},
        "ensemble_disagreement": {"value": None, "available": False, "note": "Computed in Phase 5 full-mode evaluations only.", **RELIABILITY_SCORE_DEFINITIONS["ensemble_disagreement"]},
        "ood_mahalanobis_distance": {"value": ood_val, "available": ood_val is not None, **RELIABILITY_SCORE_DEFINITIONS["ood_mahalanobis_distance"]},
        "input_quality_status": {"value": reliability_result.get("input_quality_status"), "available": True, **RELIABILITY_SCORE_DEFINITIONS["input_quality_status"]},
        "conformal_prediction_set": {"value": reliability_result.get("conformal_prediction_set"), "available": reliability_result.get("conformal_prediction_set") is not None, **RELIABILITY_SCORE_DEFINITIONS["conformal_prediction_set"]},
    }

    return {
        "prediction_status": status,
        "policy_version": policy_version,
        "reason_codes": reasons,
        "details": details,
        "next_steps": next_steps,
        "uncertainty_and_calibration_glossary": score_glossary,
    }
