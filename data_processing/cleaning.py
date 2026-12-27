"""Leakage-free data preparation writers (cleaning & harmonization without fitting imputers/scalers)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_processing.audit import scan_malformed_csv_lines
from data_processing.schemas import (
    INTERIM_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    UCI_ECHO_COLUMNS,
    UCI_HEART_DISEASE_COLUMNS,
    UCI_HEART_SITE_FILES,
)


def prepare_uci_heart_disease(
    raw_extracted_dir: Path | None = None,
    interim_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Combine and standardize UCI Heart Disease 4-site processed files without imputing missing values."""
    src_dir = raw_extracted_dir or (RAW_DIR / "heart_disease" / "extracted")
    out_interim = interim_dir or INTERIM_DIR
    out_processed = processed_dir or PROCESSED_DIR
    out_interim.mkdir(parents=True, exist_ok=True)
    out_processed.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for site_name, filename in UCI_HEART_SITE_FILES.items():
        path = src_dir / filename
        if not path.exists():
            continue
        df = pd.read_csv(
            path,
            header=None,
            names=list(UCI_HEART_DISEASE_COLUMNS),
            na_values=["?", "NA", ""],
            skipinitialspace=True,
        )
        df.insert(0, "site", site_name)
        df.insert(1, "site_record_index", range(1, len(df) + 1))
        df["patient_uid"] = [f"{site_name}_{i:04d}" for i in range(1, len(df) + 1)]
        frames.append(df)

    if not frames:
        return {"status": "skipped_missing_raw", "rows": 0}

    combined = pd.concat(frames, ignore_index=True)

    # Flag physiologically impossible zero values BEFORE converting sentinel zeros to NA.
    combined["chol_was_zero_flag"] = combined["chol"].eq(0)
    combined["trestbps_was_zero_flag"] = combined["trestbps"].eq(0)
    combined["is_exact_feature_duplicate"] = combined.duplicated(
        subset=list(UCI_HEART_DISEASE_COLUMNS[:-1]), keep="first"
    )
    combined.to_csv(out_interim / "uci_heart_disease_raw_flagged.csv", index=False)

    cleaned = combined.copy()
    cleaned.loc[cleaned["chol"] == 0, "chol"] = np.nan
    cleaned.loc[cleaned["trestbps"] == 0, "trestbps"] = np.nan
    cleaned["target_cad"] = (cleaned["num"] > 0).where(cleaned["num"].notna()).astype("Int64")

    cleaned_path = out_processed / "uci_heart_disease_cleaned.csv"
    cleaned.to_csv(cleaned_path, index=False)

    return {
        "status": "prepared",
        "rows": int(len(cleaned)),
        "sites_loaded": sorted(cleaned["site"].unique().tolist()),
        "chol_zero_flagged": int(combined["chol_was_zero_flag"].sum()),
        "trestbps_zero_flagged": int(combined["trestbps_was_zero_flag"].sum()),
        "duplicate_feature_rows": int(combined["is_exact_feature_duplicate"].sum()),
        "output_path": str(cleaned_path),
    }


def prepare_z_alizadeh_external(
    raw_extracted_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Prepare the independent Z-Alizadeh Sani cohort cleanly separated from UCI training data."""
    src_dir = raw_extracted_dir or (RAW_DIR / "external_validation" / "extracted")
    out_processed = processed_dir or PROCESSED_DIR
    out_processed.mkdir(parents=True, exist_ok=True)

    xlsx_files = sorted(src_dir.glob("*.xlsx"))
    if not xlsx_files:
        return {"status": "skipped_missing_raw", "rows": 0}

    df = pd.read_excel(xlsx_files[0])
    df.insert(0, "cohort", "z_alizadeh_sani_tehran")
    df.insert(1, "patient_uid", [f"zas_{i:04d}" for i in range(1, len(df) + 1)])

    # Documented target encoding: Cath == 'CAD' -> 1, 'Normal' -> 0
    cath_norm = df["Cath"].astype(str).str.strip().str.lower()
    df["target_cad"] = np.where(cath_norm == "cad", 1, np.where(cath_norm == "normal", 0, np.nan))

    full_out = out_processed / "external_z_alizadeh_sani_cleaned.csv"
    df.to_csv(full_out, index=False)

    # Strict harmonized overlap view with UCI Heart Disease (never synthesizing unavailable ca/thal/slope/oldpeak).
    sex_norm = df["Sex"].astype(str).str.strip().str.lower()
    sex_code = np.where(sex_norm.isin(["male", "m", "1"]), 1, np.where(sex_norm.isin(["female", "fmale", "f", "0"]), 0, np.nan))

    def _yn_to_binary(series: pd.Series | None) -> pd.Series:
        if series is None:
            return pd.Series(np.nan, index=df.index)
        norm = series.astype(str).str.strip().str.lower()
        return pd.Series(
            np.where(norm.isin(["y", "yes", "1", "true"]), 1, np.where(norm.isin(["n", "no", "0", "false"]), 0, np.nan)),
            index=df.index,
        )

    harmonized = pd.DataFrame(
        {
            "patient_uid": df["patient_uid"],
            "cohort": df["cohort"],
            "age": pd.to_numeric(df["Age"], errors="coerce"),
            "sex": sex_code,
            "trestbps": pd.to_numeric(df["BP"], errors="coerce"),
            "fbs_gt_120": np.where(pd.to_numeric(df["FBS"], errors="coerce") > 120, 1, 0),
            "exertional_chest_pain": _yn_to_binary(df.get("Exertional CP")),
            "typical_chest_pain": pd.to_numeric(df.get("Typical Chest Pain"), errors="coerce"),
            "ef_tte_pct": pd.to_numeric(df.get("EF-TTE"), errors="coerce"),
            "target_cad": df["target_cad"],
        }
    )
    harmonized_out = out_processed / "external_z_alizadeh_sani_harmonized.csv"
    harmonized.to_csv(harmonized_out, index=False)

    return {
        "status": "prepared",
        "rows": int(len(df)),
        "full_output_path": str(full_out),
        "harmonized_output_path": str(harmonized_out),
    }


def prepare_ptbxl_structured(
    raw_ecg_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Build structured PTB-XL metadata table preserving patient_id and official strat_fold."""
    src_dir = raw_ecg_dir or (RAW_DIR / "ecg")
    out_processed = processed_dir or PROCESSED_DIR
    out_processed.mkdir(parents=True, exist_ok=True)

    db_path = src_dir / "ptbxl_database.csv"
    scp_path = src_dir / "scp_statements.csv"
    if not db_path.exists() or not scp_path.exists():
        return {"status": "skipped_missing_raw", "rows": 0}

    db_df = pd.read_csv(db_path)
    scp_df = pd.read_csv(scp_path, index_col=0)
    diag_map = scp_df[scp_df["diagnostic"] == 1]["diagnostic_class"].to_dict()

    def extract_superclasses(raw_codes: str) -> list[str]:
        try:
            parsed = ast.literal_eval(str(raw_codes))
        except (ValueError, SyntaxError):
            return []
        return sorted({diag_map[code] for code in parsed if code in diag_map and pd.notna(diag_map[code])})

    superclasses = db_df["scp_codes"].apply(extract_superclasses)
    for cls_name in ("NORM", "MI", "STTC", "CD", "HYP"):
        db_df[f"ecg_superclass_{cls_name.lower()}"] = superclasses.apply(lambda xs, c=cls_name: int(c in xs))

    out_path = out_processed / "ptbxl_structured_metadata.csv"
    db_df.to_csv(out_path, index=False)

    return {
        "status": "prepared",
        "rows": int(len(db_df)),
        "unique_patients": int(db_df["patient_id"].nunique()),
        "output_path": str(out_path),
    }


def prepare_uci_echocardiogram(
    raw_extracted_dir: Path | None = None,
    interim_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Quarantine malformed CSV rows and output cleaned UCI Echocardiogram tabular measurements."""
    src_dir = raw_extracted_dir or (RAW_DIR / "echo" / "extracted")
    out_interim = interim_dir or INTERIM_DIR
    out_processed = processed_dir or PROCESSED_DIR
    out_interim.mkdir(parents=True, exist_ok=True)
    out_processed.mkdir(parents=True, exist_ok=True)

    data_path = src_dir / "echocardiogram.data"
    if not data_path.exists():
        return {"status": "skipped_missing_raw", "rows": 0}

    malformed = scan_malformed_csv_lines(data_path, expected_fields=len(UCI_ECHO_COLUMNS))
    quarantine_path = out_interim / "uci_echo_malformed_lines.txt"
    quarantine_lines = [
        f"line={item['line_number']} fields={item['actual_fields']} raw={item['raw_preview']}"
        for item in malformed
    ]
    quarantine_path.write_text("\n".join(quarantine_lines), encoding="utf-8")

    df = pd.read_csv(
        data_path,
        header=None,
        names=list(UCI_ECHO_COLUMNS),
        na_values=["?", "NA", ""],
        on_bad_lines="skip",
        skipinitialspace=True,
    )
    df.insert(0, "echo_record_id", [f"uci_echo_{i:03d}" for i in range(1, len(df) + 1)])
    # Remove administrative 'name' placeholder and flag follow-up leakage columns rather than silently keeping name.
    cleaned = df.drop(columns=["name"])
    out_path = out_processed / "uci_echocardiogram_cleaned.csv"
    cleaned.to_csv(out_path, index=False)

    return {
        "status": "prepared",
        "rows": int(len(cleaned)),
        "malformed_quarantined": len(malformed),
        "quarantine_log": str(quarantine_path),
        "output_path": str(out_path),
    }
