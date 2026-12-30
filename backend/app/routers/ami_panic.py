"""Dedicated FastAPI router for the isolated AMI vs. Panic Attack research module."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter

from ami_vs_panic import AMI_PANIC_VALIDATION_DIR
from ami_vs_panic.catalog import CLINICAL_FEATURE_INVENTORY, export_catalog


router = APIRouter(prefix="/api/v1/ami-panic", tags=["AMI vs. Panic Research"])


def _load_saved_summary() -> dict[str, Any] | None:
    p = AMI_PANIC_VALIDATION_DIR / "analysis_summary.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _default_compatibility() -> dict[str, Any]:
    return {
        "cross_dataset_pooling_allowed": False,
        "cross_dataset_incompatibility_reasons": [
            "Setting mismatch: Impending Panic (Zenodo 14184111) tracks outpatient psychiatric wearables/diaries, whereas MIMIC-IV-ED and Erbil capture acute emergency/hospital encounters.",
            "Sampling unit mismatch: person-day Day-Before-Panic (DBP) rows are temporally correlated longitudinal days, incompatible with single-stay ED visits.",
            "Feature & leakage mismatch: troponin/CK-MB/blood pressure exist in cardiac cohorts but are absent in Impending Panic; psychological scales (BSQ/ACQ/CTQ) exist only in Impending Panic.",
            "Label safety rule: non-MI rows in Erbil or MIMIC cannot be assumed to represent panic attacks.",
        ],
        "modeling_eligible": False,
        "eligible_dataset_id": None,
        "min_patients_per_class_threshold": 20,
        "eligibility_verdict": "Run scripts/run_ami_panic_pipeline.py locally to download open datasets and audit exact AMI vs. panic counts.",
    }


@router.get("/overview")
def get_ami_panic_overview() -> dict[str, Any]:
    saved = _load_saved_summary()
    if saved is not None:
        return {
            "pipeline_status": "audited",
            "generated_utc": saved.get("generated_utc"),
            "research_use_only": True,
            "clinical_safety_notice": saved.get("clinical_safety_notice"),
            "catalog": saved.get("catalog") or export_catalog(),
            "audited_datasets": saved.get("audited_datasets") or {},
            "compatibility": saved.get("compatibility") or _default_compatibility(),
            "model_evaluation": saved.get("model_evaluation"),
        }
    return {
        "pipeline_status": "pending_local_run",
        "generated_utc": None,
        "research_use_only": True,
        "clinical_safety_notice": (
            "Academic research prototype only. Never rule out acute myocardial infarction or dismiss chest-pain "
            "symptoms using a panic-attack score."
        ),
        "catalog": export_catalog(),
        "audited_datasets": {},
        "compatibility": _default_compatibility(),
        "model_evaluation": None,
    }


@router.get("/features")
def get_ami_panic_features() -> dict[str, Any]:
    return {
        "research_use_only": True,
        "feature_count": len(CLINICAL_FEATURE_INVENTORY),
        "features": CLINICAL_FEATURE_INVENTORY,
    }


@router.get("/compatibility")
def get_ami_panic_compatibility() -> dict[str, Any]:
    saved = _load_saved_summary()
    compat = (saved or {}).get("compatibility") or _default_compatibility()
    return {
        "pipeline_status": "audited" if saved is not None else "pending_local_run",
        "research_use_only": True,
        **compat,
    }
