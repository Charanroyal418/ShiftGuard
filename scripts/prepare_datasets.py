"""Prepare cleaned, un-imputed, cohort-separated outputs for Phase 3+."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.cleaning import (
    prepare_ptbxl_structured,
    prepare_uci_echocardiogram,
    prepare_uci_heart_disease,
    prepare_z_alizadeh_external,
)
from data_processing.schemas import METADATA_DIR


def run_preparation() -> dict:
    """Execute leakage-free Phase 2 preparation across all downloaded raw cohorts."""
    results = {
        "uci_heart_disease": prepare_uci_heart_disease(),
        "external_z_alizadeh_sani": prepare_z_alizadeh_external(),
        "ptbxl_structured": prepare_ptbxl_structured(),
        "uci_echocardiogram": prepare_uci_echocardiogram(),
    }
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    (METADATA_DIR / "preparation_summary.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    return results


def main() -> int:
    results = run_preparation()
    print("=== ShiftGuard Phase 2 Dataset Preparation ===")
    for name, info in results.items():
        print(f"- {name}: status={info.get('status')}, rows={info.get('rows')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
