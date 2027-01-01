"""Structured PDF assessment report generator using headless Matplotlib PdfPages."""

from __future__ import annotations

import io
import textwrap
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

from backend.app.schemas.prediction import AssessmentReportPdfRequest


def _wrap_lines(text: str, width: int = 88) -> list[str]:
    lines: list[str] = []
    for raw_line in (text or "").splitlines() or [""]:
        wrapped = textwrap.wrap(raw_line, width=width) if raw_line.strip() else [""]
        lines.extend(wrapped or [""])
    return lines


def _fmt_num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "Unavailable"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "Unavailable"
    try:
        return f"{float(value) * 100.0:.2f}%"
    except (TypeError, ValueError):
        return str(value)


def _new_page(page_title: str) -> tuple[Any, Any]:
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0.07, 0.06, 0.86, 0.88])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header bar
    ax.text(0.0, 0.99, "SHIFTGUARD — CLINICAL AI RESEARCH ASSESSMENT REPORT", fontsize=11, fontweight="bold", color="#1E293B", va="top")
    ax.text(0.0, 0.965, page_title, fontsize=8.5, color="#475569", va="top")
    ax.plot([0.0, 1.0], [0.948, 0.948], color="#CBD5E1", linewidth=0.9)
    return fig, ax


def _draw_section_header(ax: Any, y: float, title: str) -> float:
    ax.text(0.0, y, title.upper(), fontsize=9, fontweight="bold", color="#0F766E", va="top")
    ax.plot([0.0, 1.0], [y - 0.017, y - 0.017], color="#E2E8F0", linewidth=0.7)
    return y - 0.028


def _draw_kv_rows(ax: Any, y: float, rows: list[tuple[str, str]], line_step: float = 0.021) -> float:
    for key, val in rows:
        wrapped = _wrap_lines(str(val), width=64)
        ax.text(0.01, y, f"{key}:", fontsize=8, fontweight="bold", color="#334155", va="top")
        for idx, line in enumerate(wrapped):
            ax.text(0.32, y - idx * 0.016, line, fontsize=8, color="#0F172A", va="top", family="monospace" if idx == 0 and any(ch.isdigit() for ch in line) else "sans-serif")
        y -= max(line_step, len(wrapped) * 0.016 + 0.006)
    return y - 0.008


def build_assessment_report_pdf(payload: AssessmentReportPdfRequest) -> bytes:
    """Render a complete, paginated, verified research assessment PDF from actual backend payloads."""
    pred = payload.prediction or {}
    rel = payload.reliability or {}
    rel_exp = rel.get("reliability_explanation") or {}

    status = str(pred.get("prediction_status") or "UNKNOWN")
    is_accepted = status == "ACCEPTED"

    unc = pred.get("uncertainty") or {}
    ood = pred.get("ood_assessment") or {}
    qual = pred.get("input_quality") or {}
    cal = pred.get("calibration") or {}
    thresholds = pred.get("thresholds") or {}
    reasons = list(pred.get("abstention_reasons") or [])

    submitted = payload.submitted_features or {}
    total_expected = int(qual.get("expected_feature_count") or len(submitted))
    missing_keys = list(qual.get("missing_features") or [k for k, v in submitted.items() if v is None or v == ""])
    missing_count = int(qual.get("missing_count") if qual.get("missing_count") is not None else len(missing_keys))
    available_count = max(0, total_expected - missing_count)
    missing_pct = (missing_count / total_expected * 100.0) if total_expected > 0 else 0.0

    pages: list[tuple[Any, Any]] = []

    def start_page(subtitle: str) -> tuple[Any, Any, float]:
        fig, ax = _new_page(subtitle)
        pages.append((fig, ax))
        return fig, ax, 0.932

    def ensure_space(fig: Any, ax: Any, y: float, needed: float, subtitle: str) -> tuple[Any, Any, float]:
        if y - needed < 0.05:
            return start_page(subtitle)
        return fig, ax, y

    # PAGE 1: Disclaimer, Metadata, Outcome, Reliability & Missingness
    fig, ax, y = start_page(f"Assessment ID: {payload.assessment_id}  |  Generated: {payload.timestamp_iso}")

    # 2. Disclaimer Box
    box = FancyBboxPatch((0.0, y - 0.068), 1.0, 0.066, boxstyle="round,pad=0.008", facecolor="#FEF3C7", edgecolor="#D97706", linewidth=0.8)
    ax.add_patch(box)
    ax.text(0.015, y - 0.010, "ACADEMIC RESEARCH PROTOTYPE DISCLAIMER", fontsize=8.5, fontweight="bold", color="#92400E", va="top")
    disc_lines = _wrap_lines(
        "ShiftGuard is an academic ML reliability prototype, NOT a clinically validated diagnostic product. "
        "Predictions, probabilities, and abstentions must never replace physician evaluation or emergency triage.",
        width=92,
    )
    for idx, line in enumerate(disc_lines):
        ax.text(0.015, y - 0.029 - idx * 0.015, line, fontsize=7.6, color="#78350F", va="top")
    y -= 0.086

    # 3-6. Assessment Metadata
    y = _draw_section_header(ax, y, "1. Assessment Identification & Model Context")
    y = _draw_kv_rows(
        ax,
        y,
        [
            ("Assessment ID", payload.assessment_id),
            ("Date & Time (UTC)", str(pred.get("prediction_timestamp_utc") or payload.timestamp_iso)),
            ("Prediction Task", f"{payload.task_name or payload.task_id} ({payload.task_id})"),
            ("Model Name & Version", f"{payload.model_name or pred.get('model_name') or 'N/A'} ({payload.model_version or pred.get('model_version') or 'N/A'})"),
        ],
    )

    # 9-15. Prediction Result & Abstention Section
    y = _draw_section_header(ax, y, "2. Prediction Outcome & Acceptance Status")
    pred_class_text = (
        f"{pred.get('predicted_label')} (class {pred.get('predicted_class')})"
        if is_accepted
        else "No prediction issued — withheld by ShiftGuard reliability policy"
    )
    prob_text = (
        f"{_fmt_pct(pred.get('calibrated_probability'))} (raw score: {_fmt_num(pred.get('model_score'))}; note: statistical probability is NOT clinical certainty)"
        if is_accepted and pred.get("calibrated_probability") is not None
        else ("Withheld — prediction did not pass reliability checks" if not is_accepted else "Unavailable")
    )
    y = _draw_kv_rows(
        ax,
        y,
        [
            ("Acceptance Status", status),
            ("Prediction Class", pred_class_text),
            ("Predicted Probability", prob_text),
            ("Abstention Reasons", ", ".join(reasons) if reasons else "None (all research reliability gates passed)"),
        ],
    )

    if not is_accepted:
        next_steps = list(rel_exp.get("next_steps") or [])
        abs_text = " ".join(next_steps) if next_steps else f"Prediction withheld ({status}): {', '.join(reasons) or 'reliability criteria not met'}."
        y = _draw_kv_rows(ax, y, [("Abstention Explanation", abs_text)])

    # 8. Missing Data Analysis
    y = _draw_section_header(ax, y, "3. Missing-Data Completeness Analysis (35% Policy Threshold)")
    max_miss_pct = float(qual.get("max_missing_fraction_allowed") or thresholds.get("max_missing_fraction_allowed") or 0.35) * 100.0
    missing_names = ", ".join(payload.feature_labels.get(k, k) for k in missing_keys) if missing_keys else "None"
    y = _draw_kv_rows(
        ax,
        y,
        [
            ("Expected / Available / Missing", f"{total_expected} expected | {available_count} entered | {missing_count} missing"),
            ("Missing Percentage", f"{missing_pct:.1f}% (Threshold: <= {max_miss_pct:.0f}% — {'WITHIN LIMIT' if missing_pct <= max_miss_pct else 'EXCEEDED -> ABSTAINED'})"),
            ("Missing Fields", missing_names),
        ],
    )

    # 11-13. Calibration, Uncertainty & OOD Analysis
    fig, ax, y = ensure_space(fig, ax, y, 0.22, f"Assessment ID: {payload.assessment_id} (Continued)")
    y = _draw_section_header(ax, y, "4. Calibration, Uncertainty & OOD Reliability Analysis")
    cal_method = cal.get("method") or rel.get("calibration_method") or "uncalibrated"
    y = _draw_kv_rows(
        ax,
        y,
        [
            ("Calibration Status", f"{cal.get('status', 'N/A')} (method: {cal_method})"),
            ("Predictive Entropy (Norm.)", f"{_fmt_num(unc.get('entropy_norm'))} (validation cutoff: {_fmt_num(unc.get('entropy_threshold_norm') or thresholds.get('entropy_threshold_norm'))})"),
            ("Split Conformal 90% Set", str(unc.get("conformal_set")) if unc.get("conformal_set") is not None else "Not available / deferred"),
            ("Mahalanobis OOD Score", f"{_fmt_num(ood.get('mahalanobis_distance'), 3)} (95th-pct threshold: {_fmt_num(ood.get('mahalanobis_threshold') or thresholds.get('ood_mahalanobis_threshold'), 3)})"),
            ("Isolation Forest OOD Score", f"{_fmt_num(ood.get('isolation_forest_score'), 4)} (95th-pct threshold: {_fmt_num(ood.get('isolation_forest_threshold') or thresholds.get('ood_isolation_forest_threshold'), 4)})"),
            ("OOD Decision", f"is_ood_flagged={bool(ood.get('is_ood_flagged'))} | is_ood_combined(AND)={bool(ood.get('is_ood_combined'))}"),
        ],
    )

    # 7. Complete Clinical Input Summary (paginated)
    fig, ax, y = ensure_space(fig, ax, y, 0.16, f"Assessment ID: {payload.assessment_id} — Input Summary")
    y = _draw_section_header(ax, y, "5. Complete Clinical Input Summary (Manual Entry)")
    for k, v in submitted.items():
        fig, ax, y = ensure_space(fig, ax, y, 0.024, f"Assessment ID: {payload.assessment_id} — Input Summary")
        lbl = payload.feature_labels.get(k, k)
        unit = payload.feature_units.get(k, "")
        val_txt = "MISSING" if (v is None or v == "") else f"{v} {unit}".strip()
        ax.text(0.01, y, lbl[:42], fontsize=7.6, color="#1E293B", va="top")
        ax.text(0.55, y, f"({k})", fontsize=7.2, color="#64748B", va="top", family="monospace")
        ax.text(0.76, y, val_txt[:28], fontsize=7.6, color="#DC2626" if val_txt == "MISSING" else "#0F172A", fontweight="bold" if val_txt == "MISSING" else "normal", va="top", family="monospace")
        y -= 0.018
    y -= 0.014

    # 16. SHAP Feature Contributions (when available & accepted)
    exp = pred.get("explanation") or {}
    contribs = list(exp.get("feature_contributions") or [])
    fig, ax, y = ensure_space(fig, ax, y, 0.16, f"Assessment ID: {payload.assessment_id} — Explainability & Evidence")
    y = _draw_section_header(ax, y, "6. SHAP Feature Contributions (Model Behaviour Only — Not Causal)")
    if is_accepted and contribs:
        ax.text(0.01, y, f"Explainer: {exp.get('explanation_method')} | Scale: {exp.get('output_scale')}", fontsize=7.8, color="#475569", va="top")
        y -= 0.022
        for c in contribs[:12]:
            fig, ax, y = ensure_space(fig, ax, y, 0.022, f"Assessment ID: {payload.assessment_id} — SHAP Explainability")
            val = float(c.get("contribution") or 0.0)
            direction = "toward positive class" if val >= 0 else "toward negative class"
            ax.text(0.01, y, str(c.get("feature", ""))[:36], fontsize=7.6, color="#1E293B", va="top", family="monospace")
            ax.text(0.42, y, f"val={c.get('raw_value', 'missing')}", fontsize=7.4, color="#475569", va="top", family="monospace")
            ax.text(0.64, y, f"{val:+.4f} ({direction})", fontsize=7.5, color="#DC2626" if val >= 0 else "#0F766E", va="top", family="monospace")
            y -= 0.018
        ax.text(0.01, y - 0.004, "Notice: These explanations describe machine learning behaviour and do not establish medical causation.", fontsize=7.3, style="italic", color="#64748B", va="top")
        y -= 0.026
    else:
        reason_txt = exp.get("reason") or ("Prediction was withheld; local SHAP attributions were not emitted." if not is_accepted else "SHAP explanation unavailable for this assessment.")
        y = _draw_kv_rows(ax, y, [("SHAP Status", reason_txt)])

    # 17. Evidence References
    ev_list = list(pred.get("evidence") or [])
    if ev_list:
        fig, ax, y = ensure_space(fig, ax, y, 0.14, f"Assessment ID: {payload.assessment_id} — Evidence Citations")
        y = _draw_section_header(ax, y, "7. Retrieved Open-Access Evidence References (Informational Only)")
        for ev in ev_list[:5]:
            fig, ax, y = ensure_space(fig, ax, y, 0.045, f"Assessment ID: {payload.assessment_id} — Evidence Citations")
            title_lines = _wrap_lines(f"[{ev.get('document_id', '')}] {ev.get('source_title', '')} ({ev.get('publication_date') or 'N/A'})", width=86)
            for tline in title_lines:
                ax.text(0.01, y, tline, fontsize=7.6, fontweight="bold", color="#1E293B", va="top")
                y -= 0.015
            ax.text(0.02, y, str(ev.get("source_url", ""))[:88], fontsize=7.0, color="#0F766E", va="top", family="monospace")
            y -= 0.020

    # Add page numbers across all rendered pages
    total_pages = len(pages)
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for idx, (p_fig, p_ax) in enumerate(pages, start=1):
            p_ax.plot([0.0, 1.0], [0.028, 0.028], color="#CBD5E1", linewidth=0.7)
            p_ax.text(0.0, 0.014, "ShiftGuard Academic Research Prototype — Not Clinically Validated", fontsize=7.2, color="#64748B", va="center")
            p_ax.text(1.0, 0.014, f"Page {idx} of {total_pages}", fontsize=7.5, color="#334155", va="center", ha="right", family="monospace")
            pdf.savefig(p_fig)
            plt.close(p_fig)

    buf.seek(0)
    return buf.read()
