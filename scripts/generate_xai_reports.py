"""Regenerate Phase 6 XAI Markdown summary from saved Phase 6 JSON artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from explainability.pipeline import load_phase6_config, write_phase6_markdown_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate Phase 6 XAI Markdown report from JSON.")
    parser.parse_args()

    cfg = load_phase6_config()
    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    master_json = reports_dir / "phase6_xai_report.json"
    if not master_json.is_file():
        raise FileNotFoundError(f"Missing '{master_json}'. Run scripts/run_phase6_pipeline.py first.")

    master = json.loads(master_json.read_text(encoding="utf-8"))
    out_md = write_phase6_markdown_report(master, reports_dir / "phase6_xai_report.md")
    print(json.dumps({"regenerated_report": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
