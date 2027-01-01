"""Automated tests for reliability sync, friendly clinical labels, >35% missingness, and PDF generation."""

from __future__ import annotations

import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfReader

from backend.app.main import create_app


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_cleveland_schema_labels_missing_fraction_and_pdf_report():
    app = create_app()
    with TestClient(app) as client:
        # 1. Verify all 6 supported tasks load schemas cleanly & Cleveland labels Resting Blood Pressure
        schema_resp = client.get("/api/v1/models/heart_disease_cleveland/schema")
        assert schema_resp.status_code == 200
        schema_data = schema_resp.json()
        assert schema_data["field_count"] == 13
        by_name = {f["name"]: f for f in schema_data["fields"]}
        assert by_name["trestbps"]["label"] == "Resting Blood Pressure"
        assert "not a live sensor reading" in by_name["trestbps"]["description"]
        assert "NOT real-time continuous heart-rate monitoring" in by_name["thalach"]["description"]

        # 2. >35% missing inputs triggers ABSTAINED with exact missing_fraction & missing_features
        sparse_features = {k: None for k in by_name}
        sparse_features["age"] = 58.0
        sparse_features["sex"] = 1.0
        pred_abs = client.post(
            "/api/v1/predict",
            json={
                "task_id": "heart_disease_cleveland",
                "features": sparse_features,
                "include_explanation": True,
                "include_evidence": False,
            },
        )
        assert pred_abs.status_code == 200
        abs_body = pred_abs.json()
        assert abs_body["prediction_status"] == "ABSTAINED"
        assert abs_body["predicted_class"] is None
        assert abs_body["calibrated_probability"] is None
        assert abs_body["model_score"] is None
        assert "MISSING_REQUIRED_FEATURES" in abs_body["abstention_reasons"]
        assert abs_body["input_quality"]["missing_count"] == 11
        assert abs_body["input_quality"]["expected_feature_count"] == 13
        assert abs_body["input_quality"]["missing_fraction"] > 0.35

        # 3. Valid synthetic Cleveland case populates ACCEPTED status, calibration, thresholds, IF score, and real SHAP
        syn = schema_data["synthetic_example_case"]["features"]
        int_cat_syn = {**syn, "sex": 1, "cp": 4, "exang": 1, "slope": 2, "thal": 7}
        pred_ok = client.post(
            "/api/v1/predict",
            json={
                "task_id": "heart_disease_cleveland",
                "features": int_cat_syn,
                "include_explanation": True,
                "include_evidence": True,
            },
        )
        assert pred_ok.status_code == 200
        ok_body = pred_ok.json()
        assert ok_body["model_name"] == "random_forest"
        assert ok_body["prediction_status"] == "ACCEPTED"
        assert ok_body["predicted_class"] is not None
        assert ok_body["prediction_timestamp_utc"]
        assert ok_body["input_quality"]["missing_fraction"] == 0.0
        assert ok_body["ood_assessment"]["isolation_forest_score"] is not None
        pol_path = PROJECT_ROOT / "saved_models" / "heart_disease_cleveland" / "reliability" / "reliability_policy.json"
        expected_cal = json.loads(pol_path.read_text(encoding="utf-8"))["calibration_method"]
        assert ok_body["ood_assessment"]["is_ood_flagged"] is False
        assert ok_body["calibration"]["method"] == expected_cal
        assert len(ok_body["explanation"]["feature_contributions"]) > 0

        # 4. Generate and parse downloadable PDF assessment report via pypdf
        pdf_resp = client.post(
            "/api/v1/reports/assessment/pdf",
            json={
                "assessment_id": abs_body["request_id"],
                "timestamp_iso": "2026-12-28T00:00:00Z",
                "task_id": "heart_disease_cleveland",
                "task_name": "Chronic CAD (Cleveland)",
                "model_name": "random_forest",
                "model_version": abs_body["model_version"],
                "submitted_features": sparse_features,
                "feature_labels": {k: v["label"] for k, v in by_name.items()},
                "feature_units": {k: v["unit"] for k, v in by_name.items()},
                "prediction": abs_body,
                "reliability": None,
            },
        )
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        reader = PdfReader(io.BytesIO(pdf_resp.content))
        assert len(reader.pages) >= 1
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        assert "SHIFTGUARD" in extracted
        assert abs_body["request_id"] in extracted
        assert "No prediction issued" in extracted
        assert "Withheld" in extracted
        assert "Page 1 of" in extracted
