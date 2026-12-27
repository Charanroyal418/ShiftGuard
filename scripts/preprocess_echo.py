"""Run Phase 3 ECHO baseline preprocessing and EchoNet-Dynamic deferral reporting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.echo_preprocessing import run_echo_preprocessing


def main() -> int:
    result = run_echo_preprocessing()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
