"""Acquire legally accessible open-access biomedical literature for ShiftGuard RAG."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.acquisition import acquire_open_access_evidence


def main() -> int:
    parser = argparse.ArgumentParser(description="Download open-access ShiftGuard evidence sources with provenance.")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--offline-cache-only", action="store_true")
    args = parser.parse_args()

    cfg = json.loads((PROJECT_ROOT / "configs" / "phase7_backend_rag.json").read_text(encoding="utf-8"))
    manifest = acquire_open_access_evidence(cfg, mode=args.mode, offline_cache_only=args.offline_cache_only, root_dir=PROJECT_ROOT)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "source_count": manifest.get("source_count", 0),
                "errors": manifest.get("errors", []),
                "manifest_path": cfg["paths"]["evidence_manifest"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
