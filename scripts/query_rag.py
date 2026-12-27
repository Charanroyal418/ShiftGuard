"""Run a local evidence retrieval or RAG query with citation verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import get_settings
from rag.pipeline import ShiftGuardRagPipeline
from rag.retriever import EvidenceRetriever


def main() -> int:
    parser = argparse.ArgumentParser(description="Query ShiftGuard evidence retrieval or RAG pipeline.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--method", choices=("hybrid", "bm25", "dense"), default="hybrid")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip external LLM and use extractive verification.")
    parser.add_argument("--search-only", action="store_true", help="Return raw retrieved passages without answer synthesis.")
    args = parser.parse_args()

    settings = get_settings()
    cfg = settings.load_phase7_json()
    retriever = EvidenceRetriever(
        index_dir=PROJECT_ROOT / cfg["paths"]["evidence_index_dir"],
        allow_embedding_download=bool(cfg["retrieval"].get("allow_embedding_download", False)),
    )
    retriever.load()

    if args.search_only:
        res = retriever.search(
            args.query,
            top_k=args.top_k,
            method=args.method,
            min_relevance_threshold=float(cfg["retrieval"]["min_relevance_threshold"]),
        )
        print(json.dumps(res, indent=2))
        return 0

    pipe = ShiftGuardRagPipeline(
        retriever=retriever,
        provider=settings.llm_provider,
        model_name=settings.llm_model,
        allow_external_llm=settings.allow_external_llm and not args.retrieval_only,
        api_key=settings.openai_api_key,
        min_relevance_threshold=float(cfg["retrieval"]["min_relevance_threshold"]),
    )
    out = pipe.answer_query(args.query, top_k=args.top_k, method=args.method, retrieval_only=args.retrieval_only)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
