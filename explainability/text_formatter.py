"""Deterministic, template-based plain-language research explanation formatter (no external LLM)."""

from __future__ import annotations

from typing import Any


def format_plain_language_explanation(explanation: dict[str, Any]) -> str:
    """Format structured model + reliability explanation without causal or diagnostic claims."""
    task_id = explanation.get("task_id", "unknown_task")
    status = explanation.get("prediction_status", "UNKNOWN")
    rel_exp = explanation.get("reliability_explanation") or {}
    reasons = rel_exp.get("reason_codes") or []

    if status == "UNSUPPORTED_TASK":
        return (
            f"ShiftGuard cannot generate predictions or feature attributions for '{task_id}' "
            f"(reason code: {', '.join(reasons) or 'TASK_NOT_SUPPORTED'}). Required clinically validated data is unavailable. "
            "Do not use this prototype to infer panic attack or rule out acute myocardial infarction."
        )

    if status == "INVALID_INPUT":
        return (
            f"The input for '{task_id}' failed pre-prediction validation ({', '.join(reasons) or 'INVALID_INPUT'}). "
            "No model attribution was emitted; inspect required columns and valid measurement units."
        )

    if status == "ABSTAINED":
        reason_str = ", ".join(reasons) if reasons else "configured policy threshold"
        details = rel_exp.get("details") or []
        trigger_texts = [d["explanation"] for d in details if d.get("comparison", "").startswith("ABSTAIN")]
        trigger_clause = " ".join(trigger_texts)
        return (
            f"The reliability layer withheld a class prediction for '{task_id}' because of {reason_str}. "
            f"{trigger_clause} "
            "Research summary only; abstention does not establish health status or urgency."
        ).strip()

    # ACCEPTED prediction: describe observed model contributions conservatively
    pred_lbl = explanation.get("predicted_label") or f"class {explanation.get('predicted_class')}"
    contribs = explanation.get("feature_contributions") or []
    pos_feats = [f"{c['feature']} ({c['contribution']:+.4f})" for c in contribs if c["contribution"] > 0][:3]
    neg_feats = [f"{c['feature']} ({c['contribution']:+.4f})" for c in contribs if c["contribution"] < 0][:3]

    parts = [
        f"For task '{task_id}', the input passed configured research reliability checks and the model assigned '{pred_lbl}' "
        f"(explanation scale: {explanation.get('output_scale', 'model_score')})."
    ]
    if pos_feats:
        parts.append(f"Positive contributions toward class 1 were observed for {', '.join(pos_feats)}.")
    if neg_feats:
        parts.append(f"Negative contributions toward class 0 were observed for {', '.join(neg_feats)}.")
    parts.append(
        "These values describe statistical model behavior rather than causal medical mechanisms or clinical diagnosis."
    )
    return " ".join(parts)
