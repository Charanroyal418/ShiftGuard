"""Single-command Phase 7 runner: acquire evidence -> build index -> evaluate -> verify API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import create_app
from rag.acquisition import acquire_open_access_evidence
from rag.evaluation import evaluate_retrieval_and_rag
from rag.ingest import build_evidence_index
from rag.pipeline import ShiftGuardRagPipeline
from rag.retriever import EvidenceRetriever


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute complete Phase 7 evidence, RAG, and backend verification.")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--skip-acquire-if-present", action="store_true")
    parser.add_argument("--download-embeddings", action="store_true")
    args = parser.parse_args()

    cfg = json.loads((PROJECT_ROOT / "configs" / "phase7_backend_rag.json").read_text(encoding="utf-8"))
    manifest_p = PROJECT_ROOT / cfg["paths"]["evidence_manifest"]

    if args.skip_acquire_if_present and manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    else:
        print("=== Step 1: Acquiring open-access biomedical evidence ===", flush=True)
        manifest = acquire_open_access_evidence(cfg, mode=args.mode, root_dir=PROJECT_ROOT)

    print("=== Step 2: Building BM25 + FAISS evidence retrieval index ===", flush=True)
    idx_meta = build_evidence_index(
        cfg,
        allow_embedding_download=True if args.download_embeddings else None,
        root_dir=PROJECT_ROOT,
    )

    print("=== Step 3: Evaluating retrieval and citation-verified RAG ===", flush=True)
    retriever = EvidenceRetriever(
        index_dir=PROJECT_ROOT / cfg["paths"]["evidence_index_dir"],
        allow_embedding_download=True if args.download_embeddings else False,
    )
    retriever.load()
    pipe = ShiftGuardRagPipeline(
        retriever=retriever,
        min_relevance_threshold=float(cfg["retrieval"]["min_relevance_threshold"]),
    )
    eval_rep = evaluate_retrieval_and_rag(cfg, retriever, pipe, mode=args.mode, root_dir=PROJECT_ROOT)

    print("=== Step 4: Smoke-checking FastAPI v1 endpoints ===", flush=True)
    app = create_app()
    with TestClient(app) as client:
        h = client.get("/api/v1/health").json()
        tasks = client.get("/api/v1/tasks").json()
        models = client.get("/api/v1/models").json()

    print("=== ShiftGuard Phase 7 Complete ===")
    print(
        json.dumps(
            {
                "evidence_status": manifest.get("status"),
                "documents_indexed": idx_meta["document_count"],
                "chunks_indexed": idx_meta["chunk_count"],
                "semantic_backend": idx_meta["semantic_backend"],
                "rag_eval": eval_rep["rag_answer_evaluation"],
                "retrieval_eval": eval_rep["retrieval_comparison"],
                "api_loaded_models": len(models),
                "api_registered_tasks": len(tasks),
                "api_health": h["status"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
