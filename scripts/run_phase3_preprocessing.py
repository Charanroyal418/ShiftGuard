"""Single-command orchestrator for the complete supported ShiftGuard Phase 3 pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.ecg_preprocessing import run_ecg_preprocessing
from data_processing.echo_preprocessing import run_echo_preprocessing
from data_processing.pipeline_utils import load_phase3_config
from data_processing.quality_reports import generate_phase3_reports
from data_processing.tabular_preprocessing import run_tabular_preprocessing
from scripts.validate_processed_datasets import validate_all_processed


def run_complete_phase3(config_path: Path | None = None, root_dir: Path | None = None) -> dict:
    """Execute tabular, ECG, and ECHO preprocessing, validate all artifacts, and generate reports."""
    root = root_dir or PROJECT_ROOT
    cfg = load_phase3_config(config_path)

    print("[1/5] Running tabular preprocessing (UCI Heart + Z-Alizadeh Sani)...", flush=True)
    tabular_res = run_tabular_preprocessing(config=cfg, root_dir=root)

    print("[2/5] Running structured ECG preprocessing (PTB-XL + PTB-XL+ Uni-G)...", flush=True)
    ecg_res = run_ecg_preprocessing(config=cfg, root_dir=root)

    print("[3/5] Running baseline ECHO preprocessing & checking EchoNet status...", flush=True)
    echo_res = run_echo_preprocessing(config=cfg, root_dir=root)

    print("[4/5] Validating saved model-ready artifacts & raw SHA-256 integrity...", flush=True)
    validation_res = validate_all_processed(config=cfg, root_dir=root)

    print("[5/5] Generating Phase 3 data quality reports & plots...", flush=True)
    reports_res = generate_phase3_reports(config=cfg, root_dir=root)

    return {
        "tabular": tabular_res,
        "ecg": ecg_res,
        "echo": echo_res,
        "validation": validation_res,
        "reports": reports_res,
        "unsupported_tasks": {
            "heart_attack_vs_panic_attack": cfg["acute_panic_differentiation"],
            "echonet_dynamic": cfg["echo"]["echonet_blocked_reason"],
        },
    }


def main() -> int:
    summary = run_complete_phase3()
    print("=== ShiftGuard Phase 3 Pipeline Complete ===")
    print(json.dumps(summary["validation"]["bundles"], indent=2))
    print("Reports:", json.dumps(summary["reports"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
