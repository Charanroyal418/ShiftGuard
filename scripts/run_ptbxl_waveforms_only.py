"""Standalone fast runner for PTB-XL 100Hz 12-lead ECG SE-ResNet1D + Multimodal Tabular Fusion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_optimization.ptbxl_waveform import run_ptbxl_waveform_and_fusion


def main() -> int:
    ptb_dir = PROJECT_ROOT / "saved_models" / "ecg_abnormality_ptbxl" / "selected_model"
    oof_p = np.load(ptb_dir / "oof_probs.npy") if (ptb_dir / "oof_probs.npy").is_file() else None
    val_p = np.load(ptb_dir / "val_probs.npy") if (ptb_dir / "val_probs.npy").is_file() else None
    te_p = np.load(ptb_dir / "test_probs.npy") if (ptb_dir / "test_probs.npy").is_file() else None
    meta = json.loads((ptb_dir / "model_metadata.json").read_text(encoding="utf-8")) if (ptb_dir / "model_metadata.json").is_file() else {}
    res = run_ptbxl_waveform_and_fusion(
        tabular_oof_probs=oof_p,
        tabular_val_probs=val_p,
        tabular_test_probs=te_p,
        tabular_label=str(meta.get("candidate_label") or meta.get("model_name") or "ptbxl_tabular"),
        root_dir=PROJECT_ROOT,
        mode="quick",
        seed=42,
    )
    print(json.dumps({"status": res.get("status"), "waveform": res.get("waveform_test_metrics_at_selected"), "fusion": (res.get("multimodal_fusion") or {}).get("test_metrics_at_selected_threshold")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
