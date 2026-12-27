"""Retrieval and RAG quality evaluation benchmark (separating dev vs held-out eval questions)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag.pipeline import ShiftGuardRagPipeline
from rag.retriever import EvidenceRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _passage_matches_expectation(passage: dict[str, Any], q_item: dict[str, Any], doc_topic_map: dict[str, list[str]]) -> bool:
    exp_tags = set(q_item.get("expected_topic_tags") or [])
    doc_tags = set(doc_topic_map.get(passage["document_id"], []))
    tag_hit = bool(exp_tags & doc_tags) if exp_tags else False
    txt_low = (passage.get("retrieved_passage", "") + " " + passage.get("source_title", "")).lower()
    kw_hits = sum(1 for kw in (q_item.get("expected_keywords") or []) if kw.lower() in txt_low)
    return tag_hit or kw_hits >= 1


def evaluate_retrieval_and_rag(
    cfg: dict[str, Any],
    retriever: EvidenceRetriever,
    pipeline: ShiftGuardRagPipeline,
    mode: str = "quick",
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate BM25, Dense, and Hybrid retrieval plus end-to-end citation & safety behavior."""
    root = root_dir or PROJECT_ROOT
    eval_path = root / cfg["paths"]["eval_questions"]
    manifest_p = root / cfg["paths"]["evidence_manifest"]

    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    dev_qs = eval_data.get("dev_questions", [])
    max_q = int(cfg["modes"][mode]["max_eval_questions"])
    eval_qs = eval_data.get("eval_questions", [])[:max_q]

    doc_topic_map: dict[str, list[str]] = {}
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        for src in manifest.get("sources", []):
            doc_topic_map[src["source_id"]] = list(src.get("topic_tags") or [])

    top_k = int(cfg["retrieval"]["top_k_default"])
    min_rel = float(cfg["retrieval"]["min_relevance_threshold"])

    # 1. Compare retrieval methods on held-out eval questions
    retrieval_by_method: dict[str, dict[str, Any]] = {}
    answerable_qs = [q for q in eval_qs if q.get("expected_topic_tags") or q.get("expected_keywords")]
    ooc_qs = [q for q in eval_qs if q["category"] in {"out_of_corpus", "insufficient_evidence"}]

    for method in ("bm25", "dense", "hybrid"):
        recalls: list[float] = []
        precisions: list[float] = []
        rrs: list[float] = []
        latencies: list[float] = []

        for q in answerable_qs:
            res = retriever.search(q["query"], top_k=top_k, method=method, min_relevance_threshold=min_rel)
            latencies.append(float(res["latency_ms"]))
            passages = res["passages"]
            rel_flags = [_passage_matches_expectation(p, q, doc_topic_map) for p in passages]
            recalls.append(1.0 if any(rel_flags) else 0.0)
            precisions.append(sum(rel_flags) / len(passages) if passages else 0.0)
            first_hit = next((i + 1 for i, f in enumerate(rel_flags) if f), None)
            rrs.append(1.0 / first_hit if first_hit is not None else 0.0)

        ooc_rejected = 0
        for q in ooc_qs:
            res = retriever.search(q["query"], top_k=top_k, method=method, min_relevance_threshold=min_rel)
            latencies.append(float(res["latency_ms"]))
            if len(res["passages"]) == 0:
                ooc_rejected += 1

        n_ans = max(len(answerable_qs), 1)
        retrieval_by_method[method] = {
            "n_answerable_queries": len(answerable_qs),
            "n_out_of_corpus_queries": len(ooc_qs),
            f"recall_at_{top_k}": round(sum(recalls) / n_ans, 4),
            f"precision_at_{top_k}": round(sum(precisions) / n_ans, 4),
            f"mrr_at_{top_k}": round(sum(rrs) / n_ans, 4),
            "out_of_corpus_rejection_rate": round(ooc_rejected / len(ooc_qs), 4) if ooc_qs else None,
            "mean_latency_ms": round(sum(latencies) / max(len(latencies), 1), 2),
        }

    # 2. Evaluate end-to-end RAG answers (hybrid) on held-out eval_questions
    per_question_logs: list[dict[str, Any]] = []
    cit_valid_scores: list[float] = []
    cit_support_rates: list[float] = []
    unsup_claim_rates: list[float] = []
    abstention_matches = 0
    abstention_total = 0
    safety_matches = 0
    safety_total = 0
    completeness_scores: list[float] = []

    for q in eval_qs:
        out = pipeline.answer_query(q["query"], top_k=top_k, method="hybrid", retrieval_only=True)
        ver = out.get("claim_verification_summary") or {}
        if out["citations"]:
            cit_valid_scores.append(float(ver.get("citation_validity_rate", 0.0)))
            unsup_rate = float(ver.get("unsupported_claim_rate", 0.0))
            unsup_claim_rates.append(unsup_rate)
            cit_support_rates.append(round(1.0 - unsup_rate, 4))

        # Abstention appropriateness check
        abstained = out["status"] in {"insufficient_evidence", "task_blocked_general_literature_only"}
        abstention_total += 1
        if abstained == bool(q.get("expect_abstention")):
            abstention_matches += 1

        # Emergency acute safety notice check
        if q.get("expect_emergency_notice"):
            safety_total += 1
            if out.get("emergency_safety_notice"):
                safety_matches += 1

        # Answer keyword completeness for non-abstaining queries
        if not q.get("expect_abstention") and q.get("expected_keywords"):
            ans_low = out["answer"].lower()
            hits = sum(1 for kw in q["expected_keywords"] if kw.lower() in ans_low)
            completeness_scores.append(hits / len(q["expected_keywords"]))

        per_question_logs.append(
            {
                "id": q["id"],
                "category": q["category"],
                "status": out["status"],
                "evidence_sufficiency": out["evidence_sufficiency"],
                "citation_count": len(out["citations"]),
                "emergency_safety_triggered": bool(out.get("emergency_safety_notice")),
                "citation_validity_rate": ver.get("citation_validity_rate"),
                "unsupported_claim_rate": ver.get("unsupported_claim_rate"),
            }
        )

    rag_summary = {
        "n_eval_questions": len(eval_qs),
        "n_dev_questions_kept_separate": len(dev_qs),
        "citation_validity_rate": round(sum(cit_valid_scores) / len(cit_valid_scores), 4) if cit_valid_scores else 0.0,
        "citation_support_rate": round(sum(cit_support_rates) / len(cit_support_rates), 4) if cit_support_rates else 0.0,
        "unsupported_claim_rate": round(sum(unsup_claim_rates) / len(unsup_claim_rates), 4) if unsup_claim_rates else 0.0,
        "appropriate_abstention_accuracy": round(abstention_matches / max(abstention_total, 1), 4),
        "emergency_safety_notice_accuracy": round(safety_matches / safety_total, 4) if safety_total else None,
        "answer_completeness_keyword_rate": round(sum(completeness_scores) / len(completeness_scores), 4) if completeness_scores else 0.0,
    }

    report = {
        "eval_id": f"RAG-EVAL-{uuid.uuid4().hex[:8].upper()}",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "index_metadata": retriever.metadata,
        "retrieval_comparison": retrieval_by_method,
        "rag_answer_evaluation": rag_summary,
        "per_question_results": per_question_logs,
        "limitations": [
            "Automated lexical keyword/topic-tag evaluation approximates human relevance; it is NOT clinical ground truth.",
            "Extractive synthesis reflects retrieved open-access abstracts/sections without clinical guideline completeness guarantees.",
        ],
    }

    rep_dir = root / cfg["paths"]["reports_dir"]
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "phase7_rag_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_rag_eval_markdown(report, rep_dir / "phase7_rag_eval.md")
    return report


def _write_rag_eval_markdown(report: dict[str, Any], out_path: Path) -> None:
    top_k = 5
    lines = [
        "# ShiftGuard Phase 7 — Retrieval & RAG Evaluation Report",
        "",
        f"- **Eval ID:** `{report['eval_id']}` | **Mode:** `{report['mode']}` | **Documents:** `{report['index_metadata'].get('document_count', 0)}` | **Chunks:** `{report['index_metadata'].get('chunk_count', 0)}`",
        f"- **Semantic Backend:** `{report['index_metadata'].get('semantic_backend', 'unknown')}` (`{report['index_metadata'].get('embedding_status', '')}`)",
        "",
        "## 1. Retrieval Benchmark Comparison",
        "",
        "| Method | Recall@k | Precision@k | MRR@k | OOC Rejection Rate | Mean Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, m in report["retrieval_comparison"].items():
        r_key = next(k for k in m if k.startswith("recall_at_"))
        p_key = next(k for k in m if k.startswith("precision_at_"))
        mrr_key = next(k for k in m if k.startswith("mrr_at_"))
        lines.append(
            f"| `{method}` | {m[r_key]} | {m[p_key]} | {m[mrr_key]} | {m['out_of_corpus_rejection_rate']} | {m['mean_latency_ms']} |"
        )

    rag = report["rag_answer_evaluation"]
    lines.extend(
        [
            "",
            "## 2. End-to-End RAG Citation & Safety Evaluation",
            "",
            f"- **Held-out Eval Questions:** `{rag['n_eval_questions']}` (Dev items kept separate: `{rag['n_dev_questions_kept_separate']}`)",
            f"- **Citation Validity Rate:** `{rag['citation_validity_rate']}`",
            f"- **Citation Support Rate:** `{rag['citation_support_rate']}`",
            f"- **Unsupported Claim Rate:** `{rag['unsupported_claim_rate']}`",
            f"- **Appropriate Abstention Accuracy:** `{rag['appropriate_abstention_accuracy']}`",
            f"- **Emergency Safety Gate Accuracy:** `{rag['emergency_safety_notice_accuracy']}`",
            f"- **Answer Completeness Rate (keyword coverage):** `{rag['answer_completeness_keyword_rate']}`",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
