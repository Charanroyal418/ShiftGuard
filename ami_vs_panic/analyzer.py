"""Honest dataset auditing, ICD definition verification, preprocessing, and compatibility checking."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ami_vs_panic import (
    AMI_PANIC_PROCESSED_DIR,
    AMI_PANIC_RAW_DIR,
    AMI_PANIC_VALIDATION_DIR,
    PROJECT_ROOT,
)
from ami_vs_panic.catalog import (
    AMI_ICD9_PREFIXES,
    AMI_ICD10_PREFIXES,
    ANXIETY_BROAD_ICD9_PREFIXES,
    ANXIETY_BROAD_ICD10_PREFIXES,
    CHEST_PAIN_COMPLAINT_TERMS,
    PANIC_STRICT_ICD9_PREFIXES,
    PANIC_STRICT_ICD10_PREFIXES,
    export_catalog,
)


MIMIC_PLAUSIBILITY_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (85.0, 110.0),  # MIMIC-IV-ED triage temp is Fahrenheit
    "heartrate": (20.0, 260.0),
    "resprate": (4.0, 80.0),
    "o2sat": (40.0, 100.0),
    "sbp": (40.0, 300.0),
    "dbp": (20.0, 200.0),
}


def _find_table(root: Path, base_name: str) -> Path | None:
    """Locate `<base_name>.csv.gz` or `<base_name>.csv` cleanly."""
    for rel in (f"ed/{base_name}.csv.gz", f"ed/{base_name}.csv", f"{base_name}.csv.gz", f"{base_name}.csv"):
        p = root / rel
        if p.is_file():
            return p
    return None


def _normalize_icd(code: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", str(code or "")).upper()


def classify_icd_code(icd_code: Any, icd_version: Any) -> str:
    """Strictly separate AMI, confirmed panic disorder, broad anxiety, and other ICD codes."""
    norm = _normalize_icd(icd_code)
    try:
        ver = int(float(icd_version))
    except (TypeError, ValueError):
        ver = 10 if norm and norm[0].isalpha() else 9

    if ver == 10:
        if norm.startswith(AMI_ICD10_PREFIXES):
            return "confirmed_ami"
        if norm.startswith(PANIC_STRICT_ICD10_PREFIXES):
            return "confirmed_panic_disorder"
        if norm.startswith(ANXIETY_BROAD_ICD10_PREFIXES):
            return "broad_anxiety_unspecified"
        return "other"

    if norm.startswith(AMI_ICD9_PREFIXES):
        return "confirmed_ami"
    if norm.startswith(PANIC_STRICT_ICD9_PREFIXES):
        return "confirmed_panic_disorder"
    if norm.startswith(ANXIETY_BROAD_ICD9_PREFIXES):
        return "broad_anxiety_unspecified"
    return "other"


def _parse_numeric_pain(series: pd.Series) -> pd.Series:
    """Extract numeric 0-10 pain scores without fabricating text responses."""
    num = pd.to_numeric(series, errors="coerce")
    return num.where((num >= 0.0) & (num <= 10.0), np.nan)


def analyze_mimic_ed_directory(raw_dir: Path, dataset_id: str) -> dict[str, Any]:
    """Audit, standardize, and deduplicate a MIMIC-IV-ED or MIMIC-IV-ED Demo directory."""
    edstays_p = _find_table(raw_dir, "edstays")
    diag_p = _find_table(raw_dir, "diagnosis")
    triage_p = _find_table(raw_dir, "triage")
    vital_p = _find_table(raw_dir, "vitalsign")

    if not (edstays_p and diag_p and triage_p):
        return {
            "dataset_id": dataset_id,
            "present": False,
            "status": "not_downloaded",
            "missing_tables": [
                name for name, p in [("edstays", edstays_p), ("diagnosis", diag_p), ("triage", triage_p)] if p is None
            ],
        }

    edstays = pd.read_csv(edstays_p)
    diag = pd.read_csv(diag_p)
    triage = pd.read_csv(triage_p)
    vitals = pd.read_csv(vital_p) if vital_p else None

    edstays = edstays.drop_duplicates(subset=["stay_id"]).copy()
    triage = triage.drop_duplicates(subset=["stay_id"]).copy()

    # ICD classification per diagnosis row and stay-level aggregation
    diag = diag.copy()
    diag["icd_category"] = [
        classify_icd_code(c, v) for c, v in zip(diag["icd_code"], diag["icd_version"])
    ]
    stay_flags = diag.groupby("stay_id")["icd_category"].agg(lambda s: set(s)).to_dict()

    merged = edstays.merge(triage, on=["subject_id", "stay_id"], how="left", suffixes=("", "_triage"))
    merged["has_ami_icd"] = merged["stay_id"].map(lambda sid: "confirmed_ami" in stay_flags.get(sid, set()))
    merged["has_strict_panic_icd"] = merged["stay_id"].map(
        lambda sid: "confirmed_panic_disorder" in stay_flags.get(sid, set())
    )
    merged["has_broad_anxiety_icd"] = merged["stay_id"].map(
        lambda sid: "broad_anxiety_unspecified" in stay_flags.get(sid, set())
    )
    merged["is_dual_ami_and_panic_or_anxiety"] = merged["has_ami_icd"] & (
        merged["has_strict_panic_icd"] | merged["has_broad_anxiety_icd"]
    )
    merged["has_chest_pain_complaint"] = (
        merged.get("chiefcomplaint", pd.Series("", index=merged.index))
        .fillna("")
        .astype(str)
        .str.lower()
        .apply(lambda txt: any(term in txt for term in CHEST_PAIN_COMPLAINT_TERMS))
    )

    # Enforce unit plausibility without fabricating missing values
    vital_cols = [c for c in ("temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp") if c in merged.columns]
    outliers_flagged: dict[str, int] = {}
    for col in vital_cols:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
        low, high = MIMIC_PLAUSIBILITY_BOUNDS[col]
        bad = (merged[col].notna()) & ((merged[col] < low) | (merged[col] > high))
        outliers_flagged[col] = int(bad.sum())
        merged.loc[bad, col] = np.nan

    if "pain" in merged.columns:
        merged["pain_numeric"] = _parse_numeric_pain(merged["pain"])
    if "acuity" in merged.columns:
        merged["acuity"] = pd.to_numeric(merged["acuity"], errors="coerce")

    if vitals is not None and not vitals.empty:
        for col in vital_cols:
            if col in vitals.columns:
                vitals[col] = pd.to_numeric(vitals[col], errors="coerce")
                low, high = MIMIC_PLAUSIBILITY_BOUNDS[col]
                vitals.loc[(vitals[col] < low) | (vitals[col] > high), col] = np.nan
        agg_spec = {f"{col}_mean": (col, "mean") for col in vital_cols if col in vitals.columns}
        if agg_spec:
            v_agg = vitals.groupby("stay_id").agg(**agg_spec).reset_index()
            merged = merged.merge(v_agg, on="stay_id", how="left")

    # Assign clean mutually exclusive target for AMI vs. strict Panic stays ONLY (dual-coded stays excluded from binary target)
    merged["source_dataset"] = dataset_id
    merged["binary_ami_vs_panic_label"] = np.where(
        merged["has_ami_icd"] & ~merged["has_strict_panic_icd"],
        1,
        np.where(merged["has_strict_panic_icd"] & ~merged["has_ami_icd"], 0, np.nan),
    )

    AMI_PANIC_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = AMI_PANIC_PROCESSED_DIR / f"{dataset_id}_standardized.csv"
    merged.to_csv(out_csv, index=False)

    exclusive_ami = merged[merged["has_ami_icd"] & ~merged["has_strict_panic_icd"]]
    exclusive_panic = merged[merged["has_strict_panic_icd"] & ~merged["has_ami_icd"]]
    missing_rates = {
        col: round(float(merged[col].isna().mean()), 4)
        for col in [*vital_cols, "pain_numeric", "acuity", "chiefcomplaint"]
        if col in merged.columns
    }

    ami_icd_breakdown = (
        diag[diag["icd_category"] == "confirmed_ami"][["icd_version", "icd_code", "icd_title"]]
        .value_counts()
        .head(10)
        .reset_index(name="count")
        .to_dict(orient="records")
    )
    panic_icd_breakdown = (
        diag[diag["icd_category"].isin(["confirmed_panic_disorder", "broad_anxiety_unspecified"])][
            ["icd_category", "icd_version", "icd_code", "icd_title"]
        ]
        .value_counts()
        .head(10)
        .reset_index(name="count")
        .to_dict(orient="records")
    )

    return {
        "dataset_id": dataset_id,
        "present": True,
        "status": "analyzed_and_standardized",
        "processed_path": str(out_csv.relative_to(PROJECT_ROOT)),
        "total_ed_stays": int(len(merged)),
        "unique_patients": int(merged["subject_id"].nunique()),
        "duplicate_stays_removed": int(pd.read_csv(edstays_p).duplicated(subset=["stay_id"]).sum()),
        "confirmed_ami_stays": int(merged["has_ami_icd"].sum()),
        "confirmed_ami_unique_patients": int(exclusive_ami["subject_id"].nunique()),
        "strict_panic_disorder_stays": int(merged["has_strict_panic_icd"].sum()),
        "strict_panic_unique_patients": int(exclusive_panic["subject_id"].nunique()),
        "broad_anxiety_stays_separate": int(merged["has_broad_anxiety_icd"].sum()),
        "dual_ami_and_panic_or_anxiety_stays": int(merged["is_dual_ami_and_panic_or_anxiety"].sum()),
        "chest_pain_complaint_stays": int(merged["has_chest_pain_complaint"].sum()),
        "missingness_rates": missing_rates,
        "outliers_flagged_to_nan": outliers_flagged,
        "ami_icd_examples": ami_icd_breakdown,
        "panic_anxiety_icd_examples": panic_icd_breakdown,
    }


def analyze_impending_panic_directory(raw_dir: Path) -> dict[str, Any]:
    """Audit downloaded Impending Panic Symptoms longitudinal tables without altering label meaning."""
    feather_p = raw_dir / "merged_df.feather"
    if not feather_p.is_file():
        return {"dataset_id": "impending_panic_symptoms", "present": False, "status": "not_downloaded"}

    try:
        df = pd.read_feather(feather_p)
    except ImportError:
        return {
            "dataset_id": "impending_panic_symptoms",
            "present": True,
            "status": "pyarrow_required_to_read_feather",
            "label_definition_note": "Install pyarrow (`pip install pyarrow`) to inspect merged_df.feather.",
        }
    id_col = next((c for c in df.columns if "id" in c.lower() or "subject" in c.lower() or "patient" in c.lower()), None)
    dbp_col = next((c for c in df.columns if c.lower() in {"dbp", "panic", "day_before_panic", "label"}), None)
    hr_cols = [c for c in df.columns if "hr" in c.lower() or "heart" in c.lower()]
    missing_frac = round(float(df.isna().mean().mean()), 4) if not df.empty else 0.0

    return {
        "dataset_id": "impending_panic_symptoms",
        "present": True,
        "status": "analyzed_longitudinal_outpatient",
        "total_person_day_records": int(len(df)),
        "feature_count": int(df.shape[1]),
        "unique_participants": int(df[id_col].nunique()) if id_col else None,
        "target_column_detected": dbp_col,
        "positive_dbp_events": int((pd.to_numeric(df[dbp_col], errors="coerce") == 1).sum()) if dbp_col else None,
        "heart_rate_columns_sample": hr_cols[:10],
        "overall_missing_fraction": missing_frac,
        "duplicate_rows": int(df.duplicated().sum()),
        "label_definition_note": (
            "Day-Before-Panic (DBP) indicator in outpatient mood/anxiety cohort; NOT acute ED triage panic attack vs. AMI."
        ),
    }


def analyze_erbil_directory(raw_dir: Path) -> dict[str, Any]:
    """Audit Zheen Hospital Erbil Heart Attack Dataset CSV if locally present."""
    csv_files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    if not csv_files:
        return {"dataset_id": "mendeley_erbil_heart_attack", "present": False, "status": "not_downloaded"}

    df = pd.read_csv(csv_files[0])
    target_col = next((c for c in df.columns if c.strip().lower() in {"result", "output", "class"}), None)
    pos = neg = None
    if target_col:
        vals = df[target_col].astype(str).str.strip().str.lower()
        pos = int(vals.isin({"1", "positive", "pos", "yes"}).sum())
        neg = int(vals.isin({"0", "negative", "neg", "no"}).sum())
    return {
        "dataset_id": "mendeley_erbil_heart_attack",
        "present": True,
        "status": "analyzed_cardiac_biomarker_only",
        "total_records": int(len(df)),
        "columns": list(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "positive_mi_biomarker_records": pos,
        "negative_biomarker_records": neg,
        "panic_labels_present": False,
        "label_definition_note": "Negative rows reflect non-MI cardiac/other biomarker results; zero panic attack diagnoses.",
    }


def evaluate_dataset_compatibility(
    mimic_demo: dict[str, Any],
    mimic_full: dict[str, Any],
    impending_panic: dict[str, Any],
    erbil: dict[str, Any],
) -> dict[str, Any]:
    """Determine scientifically whether datasets can be combined or trained validly."""
    ed_candidates = [d for d in (mimic_full, mimic_demo) if d.get("present")]
    best_ed = ed_candidates[0] if ed_candidates else None

    min_patients_per_class = 20
    single_source_eligible = False
    eligible_dataset_id: str | None = None
    reason = "No compatible dataset currently meets patient-disjoint ED modeling criteria."

    if best_ed:
        n_ami = int(best_ed.get("confirmed_ami_unique_patients") or 0)
        n_panic = int(best_ed.get("strict_panic_unique_patients") or 0)
        if n_ami >= min_patients_per_class and n_panic >= min_patients_per_class:
            single_source_eligible = True
            eligible_dataset_id = best_ed["dataset_id"]
            reason = (
                f"Single-source ED modeling eligible on '{eligible_dataset_id}' "
                f"({n_ami} AMI patients vs. {n_panic} strict panic-disorder patients in the same ED workflow)."
            )
        else:
            reason = (
                f"Insufficient paired classes inside '{best_ed['dataset_id']}': found "
                f"{n_ami} unique AMI patient(s) and {n_panic} unique strict panic-disorder patient(s) "
                f"(minimum {min_patients_per_class} distinct patients per class required for patient-disjoint CV/testing)."
            )

    return {
        "cross_dataset_pooling_allowed": False,
        "cross_dataset_incompatibility_reasons": [
            "Setting mismatch: Impending Panic (Zenodo 14184111) tracks outpatient psychiatric wearables/diaries, whereas MIMIC-IV-ED and Erbil capture acute emergency/hospital encounters.",
            "Sampling unit mismatch: person-day Day-Before-Panic (DBP) rows are temporally correlated longitudinal days, incompatible with single-stay ED visits.",
            "Feature & leakage mismatch: troponin/CK-MB/blood pressure exist in cardiac cohorts but are 100% missing in Impending Panic; psychological scales (BSQ/ACQ/CTQ) exist only in Impending Panic. A pooled model would learn dataset origin instead of physiology.",
            "Label safety rule: non-MI rows in Erbil or MIMIC cannot be assumed to represent panic attacks.",
        ],
        "modeling_eligible": single_source_eligible,
        "eligible_dataset_id": eligible_dataset_id,
        "min_patients_per_class_threshold": min_patients_per_class,
        "eligibility_verdict": reason,
    }


def run_analysis(download_manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run full audit, preprocessing, compatibility evaluation, and save summary JSON."""
    AMI_PANIC_VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    mimic_demo = analyze_mimic_ed_directory(AMI_PANIC_RAW_DIR / "mimic_iv_ed_demo", "mimic_iv_ed_demo")
    mimic_full = analyze_mimic_ed_directory(AMI_PANIC_RAW_DIR / "mimic_iv_ed", "mimic_iv_ed_full")
    impending = analyze_impending_panic_directory(AMI_PANIC_RAW_DIR / "impending_panic_symptoms")
    erbil = analyze_erbil_directory(AMI_PANIC_RAW_DIR / "mendeley_erbil_heart_attack")

    compatibility = evaluate_dataset_compatibility(mimic_demo, mimic_full, impending, erbil)

    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "research_use_only": True,
        "clinical_safety_notice": (
            "Academic research audit only. ShiftGuard must never be used to rule out acute myocardial "
            "infarction or dismiss chest-pain symptoms as a panic attack."
        ),
        "catalog": export_catalog(),
        "download_manifest": download_manifest,
        "audited_datasets": {
            "mimic_iv_ed_demo": mimic_demo,
            "mimic_iv_ed_full": mimic_full,
            "impending_panic_symptoms": impending,
            "mendeley_erbil_heart_attack": erbil,
        },
        "compatibility": compatibility,
        "model_evaluation": None,
    }
    (AMI_PANIC_VALIDATION_DIR / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary
