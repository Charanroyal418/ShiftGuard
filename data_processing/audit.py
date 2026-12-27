"""Dataset integrity verification and clinical data quality auditing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_processing.schemas import (
    ClinicalRange,
    UCI_ECHO_COLUMNS,
    UCI_HEART_CLINICAL_RANGES,
    UCI_HEART_DISEASE_COLUMNS,
    UCI_HEART_SITE_FILES,
)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 digest of a local file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_html_error_payload(file_path: Path) -> bool:
    """Detect whether a downloaded file is actually an HTML error/login page."""
    suffix = file_path.suffix.lower()
    if suffix in {".html", ".htm"}:
        return True
    try:
        head = file_path.read_bytes()[:512].lstrip().lower()
    except OSError:
        return False
    return head.startswith(b"<!doctype html") or head.startswith(b"<html")


def scan_malformed_csv_lines(file_path: Path, expected_fields: int, delimiter: str = ",") -> list[dict[str, Any]]:
    """Inspect a raw delimited text file line-by-line and return rows with unexpected field counts."""
    malformed: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            fields = stripped.split(delimiter)
            if len(fields) != expected_fields:
                malformed.append(
                    {
                        "line_number": line_number,
                        "expected_fields": expected_fields,
                        "actual_fields": len(fields),
                        "raw_preview": stripped[:160],
                    }
                )
    return malformed


def summarize_dataframe(
    df: pd.DataFrame,
    target_col: str | None = None,
    patient_col: str | None = None,
    ranges: tuple[ClinicalRange, ...] = (),
) -> dict[str, Any]:
    """Produce a standardized quality audit dictionary for any tabular dataset."""
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_pct = {
        col: round(float(df[col].isna().mean() * 100.0), 2) if len(df) else 0.0
        for col in df.columns
    }
    duplicate_rows = int(df.duplicated().sum())

    target_dist: dict[str, int] = {}
    if target_col and target_col in df.columns:
        vc = df[target_col].value_counts(dropna=False)
        target_dist = {("MISSING" if pd.isna(k) else str(k)): int(v) for k, v in vc.items()}

    patient_summary: dict[str, Any] = {"has_patient_id": False}
    if patient_col and patient_col in df.columns:
        n_unique = int(df[patient_col].nunique(dropna=True))
        patient_summary = {
            "has_patient_id": True,
            "patient_col": patient_col,
            "unique_patients": n_unique,
            "max_records_per_patient": int(df[patient_col].value_counts().max()) if n_unique else 0,
        }

    clinical_flags: list[dict[str, Any]] = []
    for rule in ranges:
        if rule.column not in df.columns:
            continue
        series = pd.to_numeric(df[rule.column], errors="coerce")
        if rule.zero_is_invalid:
            zero_count = int((series == 0).sum())
            if zero_count > 0:
                clinical_flags.append(
                    {
                        "column": rule.column,
                        "flag": "impossible_zero",
                        "count": zero_count,
                        "unit": rule.unit,
                        "action": "flagged_for_review_converted_to_missing_only_in_cleaned_copy",
                    }
                )
        low_count = int(((series.notna()) & (series < rule.min_plausible) & (~((series == 0) & rule.zero_is_invalid))).sum())
        high_count = int(((series.notna()) & (series > rule.max_plausible)).sum())
        if low_count or high_count:
            clinical_flags.append(
                {
                    "column": rule.column,
                    "flag": "out_of_plausible_bounds",
                    "below_min_count": low_count,
                    "above_max_count": high_count,
                    "plausible_range": [rule.min_plausible, rule.max_plausible],
                    "unit": rule.unit,
                    "action": "retained_and_flagged",
                }
            )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": missing_counts,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "target_column": target_col,
        "target_distribution": target_dist,
        "patient_grouping": patient_summary,
        "clinical_flags": clinical_flags,
    }


def audit_uci_heart_disease(extracted_dir: Path) -> dict[str, Any]:
    """Validate all 4 UCI Heart Disease processed site files."""
    site_reports: dict[str, Any] = {}
    frames: list[pd.DataFrame] = []

    for site_name, filename in UCI_HEART_SITE_FILES.items():
        path = extracted_dir / filename
        if not path.exists():
            site_reports[site_name] = {"status": "missing_file", "path": str(path)}
            continue
        malformed = scan_malformed_csv_lines(path, expected_fields=len(UCI_HEART_DISEASE_COLUMNS))
        df = pd.read_csv(
            path,
            header=None,
            names=list(UCI_HEART_DISEASE_COLUMNS),
            na_values=["?", "NA", ""],
            skipinitialspace=True,
        )
        df["site"] = site_name
        df["binary_cad_target"] = np.where(df["num"].isna(), np.nan, (df["num"] > 0).astype(int))
        summary = summarize_dataframe(
            df,
            target_col="binary_cad_target",
            ranges=UCI_HEART_CLINICAL_RANGES,
        )
        summary["malformed_lines"] = malformed
        summary["raw_num_distribution"] = {
            str(k): int(v) for k, v in df["num"].value_counts(dropna=False).items()
        }
        site_reports[site_name] = summary
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return {
        "dataset_id": "uci_heart_disease",
        "sites": site_reports,
        "combined": summarize_dataframe(
            combined,
            target_col="binary_cad_target",
            ranges=UCI_HEART_CLINICAL_RANGES,
        )
        if not combined.empty
        else {"rows": 0, "columns": 0},
        "limitations": [
            "Missing BMI, height, weight, diastolic BP, resting HR, lipid subfractions (HDL/LDL/TG), HbA1c, creatinine, eGFR, smoking, troponin.",
            "Switzerland exhibits near-complete chol missingness (zeros used as missing sentinel) and Hungary/Switzerland/VA have heavy ca/thal missingness.",
            "Contains chronic coronary angiography referral cohorts rather than acute ED chest pain presentations.",
        ],
    }


def audit_z_alizadeh_sani(extracted_dir: Path) -> dict[str, Any]:
    """Validate UCI Z-Alizadeh Sani Excel dataset."""
    xlsx_candidates = sorted(extracted_dir.glob("*.xlsx"))
    if not xlsx_candidates:
        return {"dataset_id": "uci_z_alizadeh_sani", "status": "missing_file"}
    df = pd.read_excel(xlsx_candidates[0])
    target_col = "Cath" if "Cath" in df.columns else None
    summary = summarize_dataframe(df, target_col=target_col)
    return {
        "dataset_id": "uci_z_alizadeh_sani",
        "source_file": xlsx_candidates[0].name,
        "summary": summary,
        "limitations": [
            "Single-hospital cohort (303 patients, Shaheed Rajaei Center, Tehran); no patient_id column beyond row order.",
            "Uses binary symptom flags (Typical Chest Pain, Atypical, Nonanginal, Exertional CP) instead of UCI 4-class cp.",
            "Contains EF-TTE and RWMA but lacks UCI stress/fluoroscopy features (ca, thal, slope, oldpeak, thalach).",
        ],
    }


def audit_ptbxl(ecg_dir: Path) -> dict[str, Any]:
    """Validate PTB-XL metadata and PTB-XL+ structured ECG features."""
    db_path = ecg_dir / "ptbxl_database.csv"
    scp_path = ecg_dir / "scp_statements.csv"
    unig_path = ecg_dir / "unig_features.csv"

    if not db_path.exists():
        return {"dataset_id": "physionet_ptbxl_metadata", "status": "missing_file"}

    db_df = pd.read_csv(db_path)
    result: dict[str, Any] = {
        "dataset_id": "physionet_ptbxl_metadata",
        "ptbxl_database": summarize_dataframe(db_df, target_col=None, patient_col="patient_id"),
        "scp_statements_present": scp_path.exists(),
        "unig_features_present": unig_path.exists(),
        "limitations": [
            "Multiple ECG recordings can share a single patient_id; patient-level splitting using patient_id or strat_fold is mandatory.",
            "ECG MI/STTC diagnostic labels reflect electrocardiographic findings/statements, not standalone acute ED troponin-confirmed AMI rule-in/out or panic disorder labels.",
        ],
    }
    if scp_path.exists():
        scp_df = pd.read_csv(scp_path, index_col=0)
        result["scp_statements_rows"] = int(len(scp_df))
    if unig_path.exists():
        unig_df = pd.read_csv(unig_path)
        result["unig_features_shape"] = [int(unig_df.shape[0]), int(unig_df.shape[1])]
        result["ecg_id_overlap_count"] = int(len(set(db_df["ecg_id"]).intersection(set(unig_df["ecg_id"]))))
    return result


def audit_uci_echocardiogram(extracted_dir: Path) -> dict[str, Any]:
    """Validate UCI Echocardiogram dataset including malformed line isolation."""
    data_path = extracted_dir / "echocardiogram.data"
    if not data_path.exists():
        return {"dataset_id": "uci_echocardiogram", "status": "missing_file"}

    malformed = scan_malformed_csv_lines(data_path, expected_fields=len(UCI_ECHO_COLUMNS))
    df = pd.read_csv(
        data_path,
        header=None,
        names=list(UCI_ECHO_COLUMNS),
        na_values=["?", "NA", ""],
        on_bad_lines="skip",
        skipinitialspace=True,
    )
    summary = summarize_dataframe(df, target_col="alive_at_1")
    summary["malformed_lines"] = malformed
    summary["leakage_warnings"] = [
        "survival_months and still_alive are outcome/follow-up variables and leak target alive_at_1 if used as predictors.",
        "mult is an administrative/derived column that should be excluded from clinical modeling.",
    ]
    return {
        "dataset_id": "uci_echocardiogram",
        "summary": summary,
        "limitations": [
            "Small post-MI survival dataset (~132 raw lines); line 50 is malformed in the official UCI distribution and is quarantined rather than shifting columns.",
            "Missing modern 2D/3D echo fields (LVEF percentage, chamber volumes, Doppler valve gradients).",
        ],
    }


def audit_mendeley_acute(acute_dir: Path) -> dict[str, Any]:
    """Inspect any downloaded Mendeley Erbil Heart Attack CSV file."""
    csv_files = sorted(acute_dir.glob("*.csv"))
    if not csv_files:
        return {"dataset_id": "mendeley_erbil_heart_attack", "status": "missing_or_manual_download"}
    df = pd.read_csv(csv_files[0])
    target_col = "Result" if "Result" in df.columns else df.columns[-1]
    return {
        "dataset_id": "mendeley_erbil_heart_attack",
        "source_file": csv_files[0].name,
        "summary": summarize_dataframe(df, target_col=target_col),
        "limitations": [
            "NO panic attack or anxiety disorder outcomes; cannot differentiate heart attack from panic attack.",
            "Single-point Troponin & CK-MB without serial measurement timestamps, assay unit metadata, ECG waveforms, or chest pain symptom onset.",
        ],
    }
