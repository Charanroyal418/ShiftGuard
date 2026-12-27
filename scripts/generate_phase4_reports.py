"""Generate Phase 4 Markdown model comparison report from phase4_summary.json."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_evaluation.reporting import generate_phase4_markdown_report


def main() -> int:
    out = generate_phase4_markdown_report()
    print(f"Generated {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
