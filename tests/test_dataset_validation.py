"""Phase 2 dataset integrity, clinical validation, leakage-free splitting, and preparation tests."""

from __future__ import annotations

import csv
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from data_processing.audit import (
    audit_uci_heart_disease,
    compute_sha256,
    is_html_error_payload,
    scan_malformed_csv_lines,
)
from data_processing.cleaning import prepare_uci_echocardiogram, prepare_uci_heart_disease, prepare_z_alizadeh_external
from data_processing.schemas import (
    DATASET_REGISTRY,
    METADATA_DIR,
    UCI_HEART_DISEASE_COLUMNS,
)
from data_processing.splits import (
    build_patient_level_split,
    iter_leave_one_site_out,
    verify_no_group_overlap,
)
from scripts.download_datasets import _extract_zip_safely


def test_file_integrity_and_html_error_detection():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        real_csv = root / "sample.csv"
        real_csv.write_text("age,sex,num\n54,1,0\n", encoding="utf-8")
        html_fake = root / "error_download.csv"
        html_fake.write_text("<!DOCTYPE html><html><body>403 Forbidden</body></html>", encoding="utf-8")

        digest = compute_sha256(real_csv)
        assert len(digest) == 64
        assert not is_html_error_payload(real_csv)
        assert is_html_error_payload(html_fake)


def test_zip_slip_protection():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        bad_zip = root / "unsafe.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../../outside.txt", "blocked")
        with pytest.raises(ValueError, match="Unsafe zip member path"):
            _extract_zip_safely(bad_zip, root / "extracted")


def test_uci_heart_schema_missing_values_and_anomaly_flagging():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        raw_dir = root / "raw_extracted"
        raw_dir.mkdir()
        # Includes: valid row, zero chol sentinel, zero trestbps sentinel, '?' missing ca/thal
        rows = [
            "63,1,1,145,233,1,2,150,0,2.3,3,0,6,0",
            "55,1,4,130,0,0,0,120,1,1.0,2,?,?,2",
            "55,1,4,0,210,0,0,120,1,1.0,2,?,?,2",
        ]
        (raw_dir / "processed.cleveland.data").write_text("\n".join(rows) + "\n", encoding="utf-8")

        report = audit_uci_heart_disease(raw_dir)
        cleveland = report["sites"]["cleveland"]
        assert cleveland["rows"] == 3
        assert cleveland["columns"] == len(UCI_HEART_DISEASE_COLUMNS) + 2
        assert cleveland["missing_counts"]["ca"] == 2
        assert cleveland["missing_counts"]["thal"] == 2

        flags = {(f["column"], f["flag"]): f["count"] for f in cleveland["clinical_flags"]}
        assert flags[("chol", "impossible_zero")] == 1
        assert flags[("trestbps", "impossible_zero")] == 1

        prep = prepare_uci_heart_disease(
            raw_extracted_dir=raw_dir,
            interim_dir=root / "interim",
            processed_dir=root / "processed",
        )
        assert prep["status"] == "prepared"
        assert prep["chol_zero_flagged"] == 1
        assert prep["trestbps_zero_flagged"] == 1

        cleaned = pd.read_csv(root / "processed" / "uci_heart_disease_cleaned.csv")
        # Ensure missing values were NOT silently imputed during Phase 2 preparation.
        assert cleaned["ca"].isna().sum() == 2
        assert cleaned.loc[cleaned["chol_was_zero_flag"], "chol"].isna().all()
        assert cleaned.loc[cleaned["trestbps_was_zero_flag"], "trestbps"].isna().all()


def test_uci_echo_malformed_line_isolation():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        raw_dir = root / "echo"
        raw_dir.mkdir()
        sample_lines = [
            "11,0,71,0,0.26,9,4.6,14,1,1,name,1,0",
            ",?,?,77,?,?,?,?,?,2,?,name,2,?",  # 14 fields instead of 13 (UCI line-50 style defect)
            "19,0,72,0,0.38,6,4.1,14,1.7,0.588,name,1,0",
        ]
        data_file = raw_dir / "echocardiogram.data"
        data_file.write_text("\n".join(sample_lines) + "\n", encoding="utf-8")

        malformed = scan_malformed_csv_lines(data_file, expected_fields=13)
        assert len(malformed) == 1
        assert malformed[0]["line_number"] == 2

        prep = prepare_uci_echocardiogram(
            raw_extracted_dir=raw_dir,
            interim_dir=root / "interim",
            processed_dir=root / "processed",
        )
        assert prep["rows"] == 2
        assert prep["malformed_quarantined"] == 1
        cleaned = pd.read_csv(root / "processed" / "uci_echocardiogram_cleaned.csv")
        assert "name" not in cleaned.columns


def test_patient_level_split_and_leave_one_site_out():
    df = pd.DataFrame(
        {
            "patient_id": [1, 1, 2, 3, 3, 4, 5, 6, 7, 8],
            "site": ["a", "a", "a", "b", "b", "b", "c", "c", "d", "d"],
            "feature": [10, 11, 12, 20, 21, 22, 30, 31, 40, 41],
            "target": [0, 0, 1, 1, 1, 0, 0, 1, 1, 0],
        }
    )
    train_df, test_df = build_patient_level_split(df, target_col="target", patient_col="patient_id", test_size=0.3, random_state=42)
    verify_no_group_overlap(train_df["patient_id"], test_df["patient_id"])
    assert len(train_df) + len(test_df) == len(df)

    loso = list(iter_leave_one_site_out(df, site_col="site"))
    assert len(loso) == 4
    for held_site, tr, te in loso:
        assert held_site not in set(tr["site"])
        assert set(te["site"]) == {held_site}


def test_phase2_metadata_and_access_gates_exist():
    for filename in ("dataset_manifest.csv", "feature_dictionary.csv", "feasibility_report.md", "access_requirements.md"):
        assert (METADATA_DIR / filename).is_file(), f"Missing metadata artifact: {filename}"

    with (METADATA_DIR / "dataset_manifest.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {r["dataset_id"]: r for r in rows}
    assert by_id["physionet_mimic_iv_ed"]["status"] == "access_approval_required"
    assert by_id["stanford_echonet_dynamic"]["status"] == "access_approval_required"

    registry_ids = {spec.dataset_id for spec in DATASET_REGISTRY}
    assert "uci_heart_disease" in registry_ids
    assert "uci_z_alizadeh_sani" in registry_ids


def test_z_alizadeh_harmonized_handles_fmale_and_yn_flags():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        raw_dir = root / "ext"
        raw_dir.mkdir()
        df = pd.DataFrame(
            {
                "Age": [53, 67],
                "Sex": ["Male", "Fmale"],
                "BP": [110, 140],
                "FBS": [90, 135],
                "Exertional CP": ["N", "Y"],
                "Typical Chest Pain": [0, 1],
                "EF-TTE": [50, 40],
                "Cath": ["Normal", "Cad"],
            }
        )
        df.to_excel(raw_dir / "Z-Alizadeh sani dataset.xlsx", index=False)

        prep = prepare_z_alizadeh_external(raw_extracted_dir=raw_dir, processed_dir=root / "processed")
        assert prep["status"] == "prepared"
        harmonized = pd.read_csv(root / "processed" / "external_z_alizadeh_sani_harmonized.csv")
        assert harmonized["sex"].tolist() == [1, 0]
        assert harmonized["exertional_chest_pain"].tolist() == [0, 1]
        assert harmonized["fbs_gt_120"].tolist() == [0, 1]
        assert harmonized["target_cad"].tolist() == [0, 1]
