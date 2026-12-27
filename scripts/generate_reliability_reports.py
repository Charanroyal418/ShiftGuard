"""Regenerate Phase 5 Markdown reliability report from saved JSON outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reliability_experiments.pipeline import write_phase5_markdown_report


def main() -> int:
    src = PROJECT_ROOT / "reports" / "phase5" / "phase5_reliability_report.json"
    if not src.is_file():
        raise FileNotFoundError(f"Run scripts/run_phase5_pipeline.py first; missing {src}")
    master = json.loads(src.read_text(encoding="utf-8"))
    out = write_phase5_markdown_report(master, PROJECT_ROOT / "reports" / "phase5" / "phase5_reliability_report.md")
    print(f"Generated {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
