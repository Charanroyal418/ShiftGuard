"""Validate generated Phase 3 model-ready artifacts, shapes, finite matrices, and raw integrity."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.audit import compute_sha256
from data_processing.pipeline_utils import load_phase3_config


def validate_all_processed(config: dict | None = None, root_dir: Path | None = None) -> dict:
    """Verify every saved model-ready bundle and verify raw archives match manifest SHA-256."""
    root = root_dir or PROJECT_ROOT
    cfg = config or load_phase3_config(root / "configs" / "phase3_preprocessing.json")
    model_ready_root = root / cfg["paths"]["model_ready_dir"]
    manifest_path = root / cfg["paths"]["metadata_dir"] / "dataset_manifest.csv"

    raw_integrity = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rel = row.get("local_path") or ""
                expected_hash = row.get("sha256") or ""
                if rel and expected_hash:
                    p = root / rel
                    ok = p.exists() and (compute_sha256(p) == expected_hash)
                    raw_integrity[rel] = "sha256_ok" if ok else "SHA256_MISMATCH"
                    if not ok:
                        raise AssertionError(f"Raw integrity check failed for {rel}")

    bundles = {}
    for bundle_dir in sorted(p for p in model_ready_root.iterdir() if p.is_dir()):
        required = [
            "X_train.npy",
            "X_val.npy",
            "X_test.npy",
            "y_train.npy",
            "y_val.npy",
            "y_test.npy",
            "preprocessor.joblib",
            "feature_names.json",
            "schema.json",
            "label_mapping.json",
            "split_metadata.json",
            "config_snapshot.json",
        ]
        for fname in required:
            if not (bundle_dir / fname).is_file():
                raise FileNotFoundError(f"Missing required artifact {fname} in {bundle_dir}")

        X_tr = np.load(bundle_dir / "X_train.npy")
        X_va = np.load(bundle_dir / "X_val.npy")
        X_te = np.load(bundle_dir / "X_test.npy")
        y_tr = np.load(bundle_dir / "y_train.npy")
        y_va = np.load(bundle_dir / "y_val.npy")
        y_te = np.load(bundle_dir / "y_test.npy")
        feats = json.loads((bundle_dir / "feature_names.json").read_text(encoding="utf-8"))
        _ = joblib.load(bundle_dir / "preprocessor.joblib")

        assert X_tr.shape[0] == y_tr.shape[0] and X_va.shape[0] == y_va.shape[0] and X_te.shape[0] == y_te.shape[0]
        assert X_tr.shape[1] == X_va.shape[1] == X_te.shape[1] == len(feats)
        assert np.isfinite(X_tr).all() and np.isfinite(X_va).all() and np.isfinite(X_te).all()

        bundles[bundle_dir.name] = {
            "status": "valid",
            "train_shape": list(X_tr.shape),
            "val_shape": list(X_va.shape),
            "test_shape": list(X_te.shape),
            "feature_count": len(feats),
        }

    return {"raw_integrity": raw_integrity, "bundles": bundles}


def main() -> int:
    summary = validate_all_processed()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
