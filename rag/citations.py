"""Strict post-generation citation validation and claim-level support verification."""

from __future__ import annotations

import re
from typing import Any

from rag.ingest import tokenize_terms


STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "can", "may",
    "have", "has", "not", "but", "into", "about", "using", "used", "study", "studies", "evidence",
    "research", "based", "when", "where", "which", "their", "these", "those", "between", "such",
}


def _content_terms(text: str) -> set[str]:
    return {t for t in tokenize_terms(text) if t not in STOPWORDS and len(t) >= 3}


def verify_citations_and_claims(
    answer_text: str,
    retrieved_passages: list[dict[str, Any]],
    min_term_overlap: float = 0.22,
) -> dict[str, Any]:
    """Verify every inline [Ck] citation exists in retrieved_passages and check sentence support."""
    by_cid = {f"C{idx + 1}": p for idx, p in enumerate(retrieved_passages)}
    valid_citations: dict[str, dict[str, Any]] = {}
    hallucinated_refs: list[str] = []

    raw_refs = re.findall(r"\[(C\d+)\]", answer_text)
    cleaned_answer = answer_text
    for cid in dict.fromkeys(raw_refs):
        if cid not in by_cid:
            hallucinated_refs.append(cid)
            cleaned_answer = cleaned_answer.replace(f"[{cid}]", "[UNVERIFIED_CITATION_REMOVED]")
        else:
            p = by_cid[cid]
            valid_citations[cid] = {
                "citation_id": cid,
                "document_id": p["document_id"],
                "chunk_id": p["chunk_id"],
                "source_title": p["source_title"],
                "source_url": p["source_url"],
                "publication_date": p.get("publication_date"),
                "relevant_section": p.get("relevant_section"),
                "supporting_excerpt": p["retrieved_passage"][:320],
            }

    # Verify claim sentences containing citations against cited passage content
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned_answer) if s.strip()]
    claim_checks: list[dict[str, Any]] = []
    supported_count = 0
    unsupported_count = 0

    for sent in sentences:
        cids_in_sent = [c for c in re.findall(r"\[(C\d+)\]", sent) if c in valid_citations]
        if not cids_in_sent:
            continue
        sent_terms = _content_terms(re.sub(r"\[C\d+\]", "", sent))
        max_overlap = 0.0
        for cid in cids_in_sent:
            passage_terms = _content_terms(by_cid[cid]["retrieved_passage"] + " " + by_cid[cid]["source_title"])
            if sent_terms:
                overlap = len(sent_terms & passage_terms) / len(sent_terms)
                max_overlap = max(max_overlap, overlap)

        status = "supported_by_retrieved_excerpt" if max_overlap >= min_term_overlap else "insufficiently_supported"
        if status == "supported_by_retrieved_excerpt":
            supported_count += 1
        else:
            unsupported_count += 1
        claim_checks.append(
            {
                "claim": sent[:220],
                "cited_ids": cids_in_sent,
                "term_overlap": round(max_overlap, 3),
                "support_status": status,
            }
        )

    total_checked = len(claim_checks)
    unsupported_rate = round(unsupported_count / total_checked, 4) if total_checked > 0 else 0.0
    valid_rate = (
        round(len(valid_citations) / (len(valid_citations) + len(hallucinated_refs)), 4)
        if (valid_citations or hallucinated_refs)
        else 0.0
    )

    return {
        "cleaned_answer": cleaned_answer,
        "citations": list(valid_citations.values()),
        "hallucinated_citations_removed": hallucinated_refs,
        "claim_verifications": claim_checks,
        "metrics": {
            "citation_validity_rate": valid_rate,
            "supported_claims": supported_count,
            "insufficiently_supported_claims": unsupported_count,
            "unsupported_claim_rate": unsupported_rate,
        },
    }
