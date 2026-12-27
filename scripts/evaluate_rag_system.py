"""Run Phase 7 retrieval and RAG quality evaluation benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.evaluation import evaluate_retrieval_and_rag
from rag.pipeline import ShiftGuardRagPipeline
from rag.retriever import EvidenceRetriever


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ShiftGuard retrieval & RAG quality.")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    args = parser.parse_args()

    cfg = json.loads((PROJECT_ROOT / "configs" / "phase7_backend_rag.json").read_text(encoding="utf-8"))
    retriever = EvidenceRetriever(
        index_dir=PROJECT_ROOT / cfg["paths"]["evidence_index_dir"],
        allow_embedding_download=bool(cfg["retrieval"].get("allow_embedding_download", False)),
    )
    retriever.load()
    pipe = ShiftGuardRagPipeline(
        retriever=retriever,
        min_relevance_threshold=float(cfg["retrieval"]["min_relevance_threshold"]),
    )
    report = evaluate_retrieval_and_rag(cfg, retriever, pipe, mode=args.mode, root_dir=PROJECT_ROOT)
    print(
        json.dumps(
            {
                "eval_id": report["eval_id"],
                "mode": report["mode"],
                "retrieval_comparison": report["retrieval_comparison"],
                "rag_answer_evaluation": report["rag_answer_evaluation"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
