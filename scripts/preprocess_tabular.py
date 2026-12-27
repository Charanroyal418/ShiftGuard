"""Run Phase 3 tabular cardiac preprocessing (UCI Heart + Z-Alizadeh Sani)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.tabular_preprocessing import run_tabular_preprocessing


def main() -> int:
    results = run_tabular_preprocessing()
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
