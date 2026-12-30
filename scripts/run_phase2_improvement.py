"""Reproducible CLI runner for ShiftGuard Phase 2 dataset download, v2 cleaning, compatibility & validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.phase2_downloader import download_supplementary_open_datasets
from data_processing.phase2_pipeline import run_phase2_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ShiftGuard Phase 2 dataset improvements.")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading supplementary open datasets.")
    parser.add_argument("--force-download", action="store_true", help="Re-download supplementary open datasets.")
    args = parser.parse_args()

    if not args.skip_download:
        dl = download_supplementary_open_datasets(force=args.force_download)
        print("Supplementary download status:", json.dumps(dl["supplementary_downloads"], indent=2))

    report = run_phase2_pipeline(root_dir=PROJECT_ROOT)
    print("Phase 2 validation passed:", report["validation_passed"])
    print("Statlog overlap audit:", json.dumps(report["statlog_overlap_audit"], indent=2))
    print("Heart Failure external:", json.dumps(report["heart_failure_external"], indent=2))
    return 0 if report["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
