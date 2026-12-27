"""Inspect downloaded raw and prepared ShiftGuard datasets cleanly before Phase 3 preprocessing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.pipeline_utils import load_phase3_config


def main() -> int:
    cfg = load_phase3_config()
    targets = {
        "uci_heart_disease_cleaned": PROJECT_ROOT / cfg["tabular"]["uci_cleveland_csv"],
        "external_z_alizadeh_sani": PROJECT_ROOT / cfg["tabular"]["z_alizadeh_csv"],
        "ptbxl_metadata": PROJECT_ROOT / cfg["ecg"]["ptbxl_metadata_csv"],
        "ptbxl_unig_features": PROJECT_ROOT / cfg["ecg"]["ptbxl_unig_features_csv"],
        "uci_echocardiogram_cleaned": PROJECT_ROOT / cfg["echo"]["uci_echo_csv"],
    }
    report = {}
    for name, path in targets.items():
        if not path.exists():
            report[name] = {"exists": False, "path": str(path)}
            continue
        nrows_peek = 200 if name == "ptbxl_unig_features" else None
        df = pd.read_csv(path, nrows=nrows_peek)
        report[name] = {
            "exists": True,
            "path": str(path),
            "sample_or_full_shape": list(df.shape),
            "sample_columns": list(df.columns[:12]),
            "null_cells_in_loaded_slice": int(df.isna().sum().sum()),
        }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
