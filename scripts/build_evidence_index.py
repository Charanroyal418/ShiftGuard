"""Build deduplicated chunk, BM25, and FAISS retrieval index from acquired evidence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.ingest import build_evidence_index


def main() -> int:
    parser = argparse.ArgumentParser(description="Build local BM25 + FAISS evidence retrieval index.")
    parser.add_argument("--download-embeddings", action="store_true", help="Allow downloading configured SentenceTransformer model.")
    args = parser.parse_args()

    cfg = json.loads((PROJECT_ROOT / "configs" / "phase7_backend_rag.json").read_text(encoding="utf-8"))
    meta = build_evidence_index(
        cfg,
        allow_embedding_download=True if args.download_embeddings else None,
        root_dir=PROJECT_ROOT,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
