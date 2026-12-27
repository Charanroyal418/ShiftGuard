"""List all ShiftGuard Phase 4 tasks (supported, exploratory, deferred, and blocked)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_training.task_registry import export_task_registry


def main() -> int:
    tasks = export_task_registry()
    print(json.dumps(tasks, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
