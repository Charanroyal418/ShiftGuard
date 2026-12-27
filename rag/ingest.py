"""Modular document ingestion, cleaning, chunking, BM25, and FAISS indexing for ShiftGuard RAG."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def tokenize_terms(text: str) -> list[str]:
    """Deterministic lowercase alphanumeric tokenizer for BM25 and overlap checks."""
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower()) if len(t) >= 2]


def _clean_chunk_text(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_section_into_chunks(
    text: str,
    chunk_size_chars: int = 900,
    chunk_overlap_chars: int = 150,
    min_chunk_chars: int = 100,
) -> list[str]:
    """Sentence-aware overlapping character chunker preserving passage coherence."""
    cleaned = _clean_chunk_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size_chars:
        return [cleaned] if len(cleaned) >= min_chunk_chars else []

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        if not sent:
            continue
        if len(cur) + len(sent) + 1 <= chunk_size_chars:
            cur = f"{cur} {sent}".strip()
        else:
            if len(cur) >= min_chunk_chars:
                chunks.append(cur)
            # Carry tail overlap
            overlap = cur[-chunk_overlap_chars:].strip() if cur and chunk_overlap_chars > 0 else ""
            if len(sent) > chunk_size_chars:
                # Hard slice overly long single sentences
                combined = f"{overlap} {sent}".strip() if overlap else sent
                step = max(chunk_size_chars - chunk_overlap_chars, 200)
                for start in range(0, len(combined), step):
                    piece = combined[start : start + chunk_size_chars].strip()
                    if len(piece) >= min_chunk_chars:
                        chunks.append(piece)
                cur = ""
            else:
                cur = f"{overlap} {sent}".strip() if overlap else sent
    if len(cur) >= min_chunk_chars:
        chunks.append(cur)
    return chunks


def _load_documents_from_raw_dir(raw_dir: Path) -> list[dict[str, Any]]:
    """Load structured JSON/TXT/PDF evidence files cleanly, preserving provenance."""
    docs: list[dict[str, Any]] = []
    if not raw_dir.is_dir():
        return docs

    seen_hashes: set[str] = set()
    seen_titles: set[str] = set()

    for path in sorted(raw_dir.iterdir()):
        if path.suffix.lower() == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
        elif path.suffix.lower() in {".txt", ".md"}:
            txt = path.read_text(encoding="utf-8", errors="replace")
            obj = {
                "source_id": path.stem,
                "title": path.stem.replace("_", " ").title(),
                "authors": ["Local text document"],
                "publication_date": "Unknown",
                "publisher_or_journal": "Local Evidence Directory",
                "source_url": str(path.name),
                "document_type": "local_reference_text",
                "license_or_reuse_conditions": "Local research reference",
                "retrieval_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "version_or_update_date": "Unknown",
                "content_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                "text_coverage": "full_local_text",
                "topic_tags": ["general_reference"],
                "source_limitations": "Local reference text; verify provenance before external distribution.",
                "sections": [{"heading": "Document Body", "text": txt}],
            }
        elif path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = [_clean_chunk_text(p.extract_text() or "") for p in reader.pages]
            full_txt = "\n".join(p for p in pages if p)
            obj = {
                "source_id": path.stem,
                "title": path.stem.replace("_", " ").title(),
                "authors": ["PDF Document"],
                "publication_date": "Unknown",
                "publisher_or_journal": "Local PDF",
                "source_url": str(path.name),
                "document_type": "local_pdf",
                "license_or_reuse_conditions": "Local research PDF",
                "retrieval_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "version_or_update_date": "Unknown",
                "content_sha256": hashlib.sha256(full_txt.encode("utf-8")).hexdigest(),
                "text_coverage": "extracted_pdf_text",
                "topic_tags": ["general_reference"],
                "source_limitations": "PDF extracted text; verify license and page layout artifacts.",
                "sections": [{"heading": f"Page {i + 1}", "text": pg} for i, pg in enumerate(pages) if pg],
            }
        else:
            continue

        title_norm = re.sub(r"\W+", " ", str(obj.get("title", "")).lower()).strip()
        sha = str(obj.get("content_sha256") or "")
        if (sha and sha in seen_hashes) or (title_norm and title_norm in seen_titles):
            continue
        if sha:
            seen_hashes.add(sha)
        if title_norm:
            seen_titles.add(title_norm)
        docs.append(obj)
    return docs


def _encode_dense_vectors(
    texts: list[str],
    embedding_model_name: str,
    allow_download: bool,
    index_dir: Path,
) -> tuple[np.ndarray, str, str]:
    """Encode normalized dense embeddings via local SentenceTransformer cache or SVD-TFIDF fallback."""
    if not texts:
        return np.zeros((0, 64), dtype="float32"), "none", "empty_corpus"

    try:
        import os
        if not allow_download:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(embedding_model_name, local_files_only=not allow_download)
        vecs = np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype="float32")
        return vecs, "sentence_transformers", f"loaded:{embedding_model_name}"
    except Exception as exc:
        # Honest lightweight offline projection fallback (normalized TF-IDF + SVD -> cosine via IndexFlatIP)
        vec = TfidfVectorizer(max_features=4096, ngram_range=(1, 2), stop_words="english")
        tfidf_mat = vec.fit_transform(texts)
        n_comp = max(2, min(128, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1))
        if tfidf_mat.shape[0] <= 2 or tfidf_mat.shape[1] <= 2:
            dense = normalize(tfidf_mat.toarray(), norm="l2").astype("float32")
            svd = None
        else:
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = normalize(svd.fit_transform(tfidf_mat), norm="l2").astype("float32")

        joblib.dump({"vectorizer": vec, "svd": svd}, index_dir / "dense_projector.joblib")
        return dense, "tfidf_svd_dense_fallback", f"fallback_due_to:{type(exc).__name__}"


def build_evidence_index(
    cfg: dict[str, Any],
    allow_embedding_download: bool | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Process evidence documents into deduplicated chunks, BM25 statistics, and FAISS dense index."""
    root = root_dir or PROJECT_ROOT
    raw_dir = root / cfg["paths"]["evidence_raw_dir"]
    index_dir = root / cfg["paths"]["evidence_index_dir"]
    index_dir.mkdir(parents=True, exist_ok=True)

    ing_cfg = cfg["ingestion"]
    ret_cfg = cfg["retrieval"]
    allow_dl = bool(ret_cfg.get("allow_embedding_download", False)) if allow_embedding_download is None else allow_embedding_download

    docs = _load_documents_from_raw_dir(raw_dir)
    chunks: list[dict[str, Any]] = []
    seen_chunk_hashes: set[str] = set()

    for doc in docs:
        doc_id = str(doc["source_id"])
        chunk_counter = 0
        for sec in doc.get("sections", []):
            heading = str(sec.get("heading") or "Body")
            sub_chunks = split_section_into_chunks(
                str(sec.get("text") or ""),
                chunk_size_chars=int(ing_cfg["chunk_size_chars"]),
                chunk_overlap_chars=int(ing_cfg["chunk_overlap_chars"]),
                min_chunk_chars=int(ing_cfg["min_chunk_chars"]),
            )
            for txt in sub_chunks:
                c_sha = hashlib.sha256(txt.lower().encode("utf-8")).hexdigest()
                if c_sha in seen_chunk_hashes:
                    continue
                seen_chunk_hashes.add(c_sha)
                chunk_counter += 1
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}__c{chunk_counter:03d}",
                        "document_id": doc_id,
                        "source_title": doc["title"],
                        "source_url": doc["source_url"],
                        "publication_date": doc.get("publication_date"),
                        "publisher_or_journal": doc.get("publisher_or_journal"),
                        "doi": doc.get("doi"),
                        "pmid": doc.get("pmid"),
                        "pmcid": doc.get("pmcid"),
                        "document_type": doc.get("document_type"),
                        "license_or_reuse_conditions": doc.get("license_or_reuse_conditions"),
                        "topic_tags": doc.get("topic_tags", []),
                        "section_heading": heading,
                        "source_limitations": doc.get("source_limitations"),
                        "text": txt,
                    }
                )

    # Persist chunks JSONL
    chunks_path = index_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as fh:
        for ch in chunks:
            fh.write(json.dumps(ch, ensure_ascii=False) + "\n")

    # Build BM25 index artifacts
    tokenized_docs = [tokenize_terms(f"{ch['source_title']} {ch['section_heading']} {ch['text']}") for ch in chunks]
    n_docs = len(tokenized_docs)
    df: Counter[str] = Counter()
    tf_list: list[dict[str, int]] = []
    doc_lens: list[int] = []
    for toks in tokenized_docs:
        counts = Counter(toks)
        tf_list.append(dict(counts))
        doc_lens.append(len(toks))
        for term in counts:
            df[term] += 1

    idf = {
        term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for term, freq in df.items()
    }
    avgdl = float(sum(doc_lens) / n_docs) if n_docs > 0 else 0.0
    bm25_payload = {
        "n_docs": n_docs,
        "avgdl": avgdl,
        "k1": float(ret_cfg.get("bm25_k1", 1.5)),
        "b": float(ret_cfg.get("bm25_b", 0.75)),
        "idf": idf,
        "doc_lens": doc_lens,
        "tf": tf_list,
    }
    (index_dir / "bm25_index.json").write_text(json.dumps(bm25_payload), encoding="utf-8")

    # Build dense FAISS index (if corpus non-empty)
    texts = [f"{ch['source_title']} — {ch['section_heading']}: {ch['text']}" for ch in chunks]
    vecs, sem_backend, emb_status = _encode_dense_vectors(
        texts,
        embedding_model_name=str(ret_cfg["embedding_model"]),
        allow_download=allow_dl,
        index_dir=index_dir,
    )
    if len(vecs) > 0:
        faiss_index = faiss.IndexFlatIP(vecs.shape[1])
        faiss_index.add(vecs)
        faiss.write_index(faiss_index, str(index_dir / "faiss.index"))
    else:
        empty_idx = faiss.IndexFlatIP(64)
        faiss.write_index(empty_idx, str(index_dir / "faiss.index"))

    fingerprint_src = "|".join(f"{d['source_id']}:{d.get('content_sha256', '')}" for d in docs)
    index_meta = {
        "index_version": "shiftguard-index-v1.0",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "document_count": len(docs),
        "chunk_count": len(chunks),
        "source_fingerprint": hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()[:16],
        "semantic_backend": sem_backend,
        "embedding_model_configured": ret_cfg["embedding_model"],
        "embedding_status": emb_status,
        "vector_dim": int(vecs.shape[1]) if len(vecs) > 0 else 64,
        "chunk_size_chars": int(ing_cfg["chunk_size_chars"]),
        "chunk_overlap_chars": int(ing_cfg["chunk_overlap_chars"]),
    }
    (index_dir / "index_metadata.json").write_text(json.dumps(index_meta, indent=2), encoding="utf-8")
    return index_meta
