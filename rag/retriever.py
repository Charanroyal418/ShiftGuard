"""Hybrid (BM25 + FAISS dense RRF), metadata-filtered evidence retriever with provenance."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import faiss
import joblib
import numpy as np
from sklearn.preprocessing import normalize

from rag.citations import STOPWORDS
from rag.ingest import tokenize_terms


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EvidenceRetriever:
    """Persistent hybrid local evidence retriever supporting bm25, dense, and RRF hybrid search."""

    def __init__(self, index_dir: Path | None = None, allow_embedding_download: bool = False) -> None:
        self.index_dir = Path(index_dir) if index_dir else (PROJECT_ROOT / "datasets" / "evidence" / "index")
        self.allow_embedding_download = allow_embedding_download
        self._chunks: list[dict[str, Any]] = []
        self._bm25: dict[str, Any] = {}
        self._faiss_index: Any = None
        self._dense_projector: Any = None
        self._st_model: Any = None
        self._meta: dict[str, Any] = {}
        self._loaded: bool = False
        self._load_error: str | None = None

    def load(self) -> bool:
        """Load persisted chunks, BM25 statistics, and FAISS index safely without crashing if unbuilt."""
        chunks_p = self.index_dir / "chunks.jsonl"
        bm25_p = self.index_dir / "bm25_index.json"
        meta_p = self.index_dir / "index_metadata.json"
        faiss_p = self.index_dir / "faiss.index"
        proj_p = self.index_dir / "dense_projector.joblib"

        if not (chunks_p.is_file() and bm25_p.is_file() and meta_p.is_file()):
            self._loaded = False
            self._load_error = "Evidence index files not found. Run build_evidence_index first."
            return False

        self._chunks = [
            json.loads(line)
            for line in chunks_p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self._bm25 = json.loads(bm25_p.read_text(encoding="utf-8"))
        self._meta = json.loads(meta_p.read_text(encoding="utf-8"))

        if faiss_p.is_file():
            self._faiss_index = faiss.read_index(str(faiss_p))
        if self._meta.get("semantic_backend") == "tfidf_svd_dense_fallback" and proj_p.is_file():
            self._dense_projector = joblib.load(proj_p)
        elif self._meta.get("semantic_backend") == "sentence_transformers":
            try:
                import os
                if not self.allow_embedding_download:
                    os.environ.setdefault("HF_HUB_OFFLINE", "1")
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(
                    self._meta["embedding_model_configured"],
                    local_files_only=not self.allow_embedding_download,
                )
            except Exception as exc:
                self._st_model = None
                self._load_error = f"Semantic encoder unavailable at runtime ({type(exc).__name__}); using BM25."
        self._loaded = True
        return True

    @property
    def is_ready(self) -> bool:
        return self._loaded and len(self._chunks) > 0

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def _matches_filters(self, chunk: dict[str, Any], filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        if filters.get("topic_tag"):
            if filters["topic_tag"] not in (chunk.get("topic_tags") or []):
                return False
        if filters.get("source_id"):
            if chunk.get("document_id") != filters["source_id"]:
                return False
        if filters.get("document_type"):
            if chunk.get("document_type") != filters["document_type"]:
                return False
        return True

    def _bm25_scores(self, query: str) -> np.ndarray:
        n_docs = len(self._chunks)
        scores = np.zeros(n_docs, dtype=float)
        q_terms = tokenize_terms(query)
        if not q_terms or n_docs == 0:
            return scores

        idf = self._bm25.get("idf", {})
        tf_list = self._bm25.get("tf", [])
        doc_lens = self._bm25.get("doc_lens", [])
        avgdl = float(self._bm25.get("avgdl") or 1.0)
        k1 = float(self._bm25.get("k1", 1.5))
        b = float(self._bm25.get("b", 0.75))

        for i in range(n_docs):
            dl = max(doc_lens[i], 1)
            tf = tf_list[i]
            s = 0.0
            for term in q_terms:
                if term not in tf or term not in idf:
                    continue
                freq = tf[term]
                denom = freq + k1 * (1.0 - b + b * dl / avgdl)
                s += float(idf[term]) * (freq * (k1 + 1.0)) / max(denom, 1e-9)
            scores[i] = s
        return scores

    def _dense_scores(self, query: str) -> tuple[np.ndarray, bool]:
        n_docs = len(self._chunks)
        if n_docs == 0 or self._faiss_index is None or self._faiss_index.ntotal == 0:
            return np.zeros(n_docs, dtype=float), False

        q_vec: np.ndarray | None = None
        if self._st_model is not None:
            q_vec = np.asarray(
                self._st_model.encode([query], normalize_embeddings=True, show_progress_bar=False),
                dtype="float32",
            )
        elif self._dense_projector is not None:
            mat = self._dense_projector["vectorizer"].transform([query])
            svd = self._dense_projector["svd"]
            proj = svd.transform(mat) if svd is not None else mat.toarray()
            q_vec = normalize(proj, norm="l2").astype("float32")

        if q_vec is None or q_vec.shape[1] != self._faiss_index.d:
            return np.zeros(n_docs, dtype=float), False

        k_search = min(n_docs, 100)
        sims, ids = self._faiss_index.search(q_vec, k_search)
        out = np.zeros(n_docs, dtype=float)
        for sim, idx in zip(sims[0], ids[0]):
            if 0 <= idx < n_docs:
                out[idx] = max(0.0, float(sim))
        return out, True

    def search(
        self,
        query: str,
        top_k: int = 5,
        method: str = "hybrid",
        filters: dict[str, Any] | None = None,
        min_relevance_threshold: float = 0.08,
        rrf_k: int = 60,
        rerank_budget: int = 15,
    ) -> dict[str, Any]:
        """Retrieve relevant deduplicated passages with source-level provenance and scores."""
        t0 = time.perf_counter()
        if not self._loaded:
            self.load()
        if not self.is_ready:
            return {
                "passages": [],
                "retrieval_method_used": "unavailable",
                "index_version": self._meta.get("index_version", "not_built"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": self._load_error or "Evidence index is empty.",
            }

        q_terms = set(tokenize_terms(query))
        if not q_terms:
            return {
                "passages": [],
                "retrieval_method_used": method,
                "index_version": self._meta.get("index_version"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "Empty or non-alphanumeric query.",
            }

        content_q_terms = {t for t in q_terms if t not in STOPWORDS and len(t) >= 3} or q_terms

        bm25_raw = self._bm25_scores(query)
        dense_raw, dense_ok = self._dense_scores(query) if method in {"dense", "hybrid"} else (np.zeros(len(self._chunks)), False)

        used_method = method
        if method == "dense" and not dense_ok:
            used_method = "bm25_fallback"
        elif method == "hybrid" and not dense_ok:
            used_method = "bm25_fallback"

        # Saturating bounded BM25 score avoids inflating single generic word hits via max-normalization
        bm25_norm = bm25_raw / (bm25_raw + 4.0)

        bm25_order = np.argsort(-bm25_raw)
        dense_order = np.argsort(-dense_raw)
        bm25_rank = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        dense_rank = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        candidates: list[tuple[int, float, float]] = []
        for idx, ch in enumerate(self._chunks):
            if not self._matches_filters(ch, filters):
                continue
            c_terms = set(tokenize_terms(f"{ch['source_title']} {ch['text']}"))
            term_coverage = len(content_q_terms & c_terms) / max(len(content_q_terms), 1)
            has_lexical_evidence = term_coverage >= 0.25 and float(bm25_raw[idx]) >= 2.2
            has_semantic_evidence = dense_ok and float(dense_raw[idx]) >= 0.36

            if used_method == "bm25" or used_method == "bm25_fallback":
                if not has_lexical_evidence:
                    continue
                score = float(bm25_norm[idx])
            elif used_method == "dense":
                if not (has_semantic_evidence or (term_coverage >= 0.35 and float(dense_raw[idx]) >= 0.26)):
                    continue
                score = float(dense_raw[idx])
            else:
                if not (has_lexical_evidence or has_semantic_evidence):
                    continue
                rrf = (1.0 / (rrf_k + bm25_rank[idx])) + (1.0 / (rrf_k + dense_rank[idx]))
                rrf_norm = rrf / (2.0 / (rrf_k + 1.0))
                score = 0.45 * rrf_norm + 0.30 * float(bm25_norm[idx]) + 0.25 * float(dense_raw[idx])

            if score >= max(min_relevance_threshold, 0.20):
                candidates.append((idx, round(score, 4), term_coverage))

        candidates.sort(key=lambda x: x[1], reverse=True)
        # Lightweight exact-phrase / coverage reranking within budget
        rerank_pool = candidates[: max(top_k, rerank_budget)]
        rerank_pool.sort(key=lambda x: (0.80 * x[1] + 0.20 * x[2]), reverse=True)

        passages: list[dict[str, Any]] = []
        seen_prefixes: set[str] = set()
        for idx, score, _cov in rerank_pool:
            ch = self._chunks[idx]
            prefix = ch["text"][:110].lower()
            if prefix in seen_prefixes:
                continue
            seen_prefixes.add(prefix)
            passages.append(
                {
                    "document_id": ch["document_id"],
                    "chunk_id": ch["chunk_id"],
                    "source_title": ch["source_title"],
                    "source_url": ch["source_url"],
                    "publication_date": ch.get("publication_date"),
                    "publisher_or_journal": ch.get("publisher_or_journal"),
                    "doi": ch.get("doi"),
                    "pmid": ch.get("pmid"),
                    "pmcid": ch.get("pmcid"),
                    "license_or_reuse_conditions": ch.get("license_or_reuse_conditions"),
                    "relevant_section": ch["section_heading"],
                    "retrieved_passage": ch["text"],
                    "retrieval_score": score,
                    "retrieval_method": used_method,
                    "source_limitations": ch.get("source_limitations"),
                }
            )
            if len(passages) >= top_k:
                break

        return {
            "passages": passages,
            "retrieval_method_used": used_method,
            "index_version": self._meta.get("index_version"),
            "semantic_backend": self._meta.get("semantic_backend"),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "retrieval_score_note": "Similarity/ranking metric only — NEVER treat as clinical confidence.",
        }
