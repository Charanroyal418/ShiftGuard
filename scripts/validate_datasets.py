"""Validate all downloaded Phase 2 datasets and emit JSON quality audit report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.audit import (
    audit_mendeley_acute,
    audit_ptbxl,
    audit_uci_echocardiogram,
    audit_uci_heart_disease,
    audit_z_alizadeh_sani,
)
from data_processing.schemas import METADATA_DIR, RAW_DIR


def run_validation() -> dict:
    """Run quality checks on every downloaded raw dataset without modifying raw files."""
    report = {
        "uci_heart_disease": audit_uci_heart_disease(RAW_DIR / "heart_disease" / "extracted"),
        "uci_z_alizadeh_sani": audit_z_alizadeh_sani(RAW_DIR / "external_validation" / "extracted"),
        "physionet_ptbxl": audit_ptbxl(RAW_DIR / "ecg"),
        "uci_echocardiogram": audit_uci_echocardiogram(RAW_DIR / "echo" / "extracted"),
        "mendeley_erbil_heart_attack": audit_mendeley_acute(RAW_DIR / "acute_cardiac"),
    }
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = METADATA_DIR / "validation_summary.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = run_validation()
    print("=== ShiftGuard Phase 2 Dataset Validation Summary ===")
    for name, section in report.items():
        if "sites" in section:
            combined = section.get("combined", {})
            print(f"- {name}: rows={combined.get('rows', 0)}, cols={combined.get('columns', 0)}")
            for site, sdata in section["sites"].items():
                print(
                    f"    * {site}: rows={sdata.get('rows', 0)}, "
                    f"flags={len(sdata.get('clinical_flags', []))}, "
                    f"status={sdata.get('status', 'ok')}"
                )
        elif "summary" in section:
            s = section["summary"]
            print(
                f"- {name}: rows={s.get('rows', 0)}, cols={s.get('columns', 0)}, "
                f"dups={s.get('duplicate_rows', 0)}, malformed={len(s.get('malformed_lines', []))}"
            )
        elif "ptbxl_database" in section:
            p = section["ptbxl_database"]
            print(
                f"- {name}: rows={p.get('rows', 0)}, "
                f"unique_patients={p.get('patient_grouping', {}).get('unique_patients', 0)}"
            )
        else:
            print(f"- {name}: status={section.get('status', 'unknown')}")
    print(f"Saved full audit JSON to {METADATA_DIR / 'validation_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
