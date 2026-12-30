"""Tests for AMI vs. Panic dataset auditing, ICD classification, compatibility gating, and API routes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from ami_vs_panic.analyzer import (
    analyze_mimic_ed_directory,
    classify_icd_code,
    evaluate_dataset_compatibility,
)
from backend.app.main import create_app


def test_icd_classification_separates_ami_panic_and_broad_anxiety() -> None:
    assert classify_icd_code("I21.4", 10) == "confirmed_ami"
    assert classify_icd_code("41001", 9) == "confirmed_ami"
    assert classify_icd_code("F41.0", 10) == "confirmed_panic_disorder"
    assert classify_icd_code("30001", 9) == "confirmed_panic_disorder"
    assert classify_icd_code("F41.9", 10) == "broad_anxiety_unspecified"
    assert classify_icd_code("30000", 9) == "broad_anxiety_unspecified"


def test_mimic_ed_audit_handles_duplicates_dual_codes_and_outliers(tmp_path: Path) -> None:
    ed_dir = tmp_path / "ed"
    ed_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {"subject_id": 1, "stay_id": 10, "intime": "2020-01-01", "outtime": "2020-01-02", "gender": "M", "arrival_transport": "AMBULANCE", "disposition": "ADMITTED"},
            {"subject_id": 1, "stay_id": 10, "intime": "2020-01-01", "outtime": "2020-01-02", "gender": "M", "arrival_transport": "AMBULANCE", "disposition": "ADMITTED"},
            {"subject_id": 2, "stay_id": 20, "intime": "2020-01-03", "outtime": "2020-01-04", "gender": "F", "arrival_transport": "WALK IN", "disposition": "HOME"},
            {"subject_id": 3, "stay_id": 30, "intime": "2020-01-05", "outtime": "2020-01-06", "gender": "M", "arrival_transport": "WALK IN", "disposition": "ADMITTED"},
        ]
    ).to_csv(ed_dir / "edstays.csv.gz", index=False)

    pd.DataFrame(
        [
            {"subject_id": 1, "stay_id": 10, "temperature": 98.4, "heartrate": 102, "resprate": 20, "o2sat": 96, "sbp": 140, "dbp": 88, "pain": "8", "acuity": 2, "chiefcomplaint": "Chest Pain"},
            {"subject_id": 2, "stay_id": 20, "temperature": 98.6, "heartrate": 115, "resprate": 24, "o2sat": 99, "sbp": 135, "dbp": 85, "pain": "unable", "acuity": 3, "chiefcomplaint": "Anxiety / Palpitations"},
            {"subject_id": 3, "stay_id": 30, "temperature": 98.1, "heartrate": 999, "resprate": 18, "o2sat": 95, "sbp": 120, "dbp": 80, "pain": "5", "acuity": 2, "chiefcomplaint": "Chest Tightness"},
        ]
    ).to_csv(ed_dir / "triage.csv.gz", index=False)

    pd.DataFrame(
        [
            {"subject_id": 1, "stay_id": 10, "seq_num": 1, "icd_code": "I214", "icd_version": 10, "icd_title": "NSTEMI"},
            {"subject_id": 2, "stay_id": 20, "seq_num": 1, "icd_code": "F410", "icd_version": 10, "icd_title": "Panic disorder"},
            {"subject_id": 3, "stay_id": 30, "seq_num": 1, "icd_code": "I219", "icd_version": 10, "icd_title": "AMI unspecified"},
            {"subject_id": 3, "stay_id": 30, "seq_num": 2, "icd_code": "F410", "icd_version": 10, "icd_title": "Panic disorder"},
        ]
    ).to_csv(ed_dir / "diagnosis.csv.gz", index=False)

    audit = analyze_mimic_ed_directory(tmp_path, "mimic_test_fixture")
    assert audit["present"] is True
    assert audit["total_ed_stays"] == 3
    assert audit["duplicate_stays_removed"] == 1
    assert audit["confirmed_ami_stays"] == 2
    assert audit["strict_panic_disorder_stays"] == 2
    assert audit["dual_ami_and_panic_or_anxiety_stays"] == 1
    assert audit["outliers_flagged_to_nan"]["heartrate"] == 1

    compat = evaluate_dataset_compatibility(audit, {"present": False}, {"present": False}, {"present": False})
    assert compat["cross_dataset_pooling_allowed"] is False
    assert compat["modeling_eligible"] is False


def test_ami_panic_api_endpoints_expose_research_audit() -> None:
    app = create_app()
    with TestClient(app) as client:
        ov = client.get("/api/v1/ami-panic/overview")
        assert ov.status_code == 200
        body = ov.json()
        assert body["research_use_only"] is True
        assert body["compatibility"]["cross_dataset_pooling_allowed"] is False
        assert any(d["dataset_id"] == "mimic_iv_ed_demo" for d in body["catalog"])

        ft = client.get("/api/v1/ami-panic/features")
        assert ft.status_code == 200
        assert ft.json()["feature_count"] >= 5

        comp = client.get("/api/v1/ami-panic/compatibility")
        assert comp.status_code == 200
        assert comp.json()["cross_dataset_pooling_allowed"] is False
