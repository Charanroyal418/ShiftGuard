import os
import glob
import re
import numpy as np

try:
    import faiss
    HAS_FAISS = True
except Exception:
    faiss = None
    HAS_FAISS = False


def _resolve_folder(folder):
    if os.path.exists(folder):
        return folder
    alt = os.path.join(os.path.dirname(__file__), "..", folder)
    return alt if os.path.exists(alt) else folder


def load_docs(folder="data/docs"):
    folder = _resolve_folder(folder)
    docs = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(path, encoding="utf-8", errors="ignore") as f:
            docs[os.path.basename(path)] = f.read()
    return docs


def chunk_text(text, size=200, overlap=40):
    """Split text into pieces of `size` words that overlap by `overlap` words."""
    words = text.split()
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if len(piece) < 20 and chunks:
            break
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


class Index:
    """Document index supporting TF-IDF or SBERT embeddings, backed by FAISS when installed."""

    def __init__(self, backend="tfidf", size=200, overlap=40,
                 folder="data/docs", model_name="all-MiniLM-L6-v2",
                 use_faiss=True):
        self.backend = backend
        self.chunks = []
        for name, text in load_docs(folder).items():
            for i, c in enumerate(chunk_text(text, size, overlap)):
                self.chunks.append({"id": f"{name}#{i}", "source": name, "text": c})
        assert self.chunks, f"No .txt documents found in {folder}"
        texts = [c["text"] for c in self.chunks]

        if backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            mat = self.vec.fit_transform(texts).toarray().astype(np.float32)
        elif backend == "sbert":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            mat = self.model.encode(texts, normalize_embeddings=True).astype(np.float32)
        else:
            raise ValueError(backend)

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = mat / norms

        self.faiss_index = None
        self.vector_engine = "numpy"
        if use_faiss and HAS_FAISS:
            idx = faiss.IndexFlatIP(self.matrix.shape[1])
            idx.add(np.ascontiguousarray(self.matrix, dtype=np.float32))
            self.faiss_index = idx
            self.vector_engine = "faiss"

    def search(self, query, k=3, min_score=None):
        if self.backend == "tfidf":
            q = self.vec.transform([query]).toarray().astype(np.float32)
        else:
            q = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        q_norm = np.linalg.norm(q, axis=1, keepdims=True)
        q_norm[q_norm == 0] = 1.0
        q = np.ascontiguousarray(q / q_norm, dtype=np.float32)

        k_eff = min(k, len(self.chunks))
        if self.faiss_index is not None:
            sims, top = self.faiss_index.search(q, k_eff)
            sims = sims[0]
            top = top[0]
            results = [
                {**self.chunks[int(i)], "score": round(float(s), 3)}
                for i, s in zip(top, sims) if i >= 0
            ]
        else:
            sims = (self.matrix @ q[0]).ravel()
            top = np.argsort(-sims)[:k_eff]
            results = [{**self.chunks[i], "score": round(float(sims[i]), 3)} for i in top]

        if min_score is not None:
            results = [r for r in results if r["score"] >= min_score]
        return results


CP_TEXT = {
    1: "typical angina chest pain",
    2: "atypical angina chest pain",
    3: "non-anginal chest pain",
    4: "asymptomatic no chest pain symptoms",
}


def _is_valid(val):
    return val is not None and val == val


def patient_query(row):
    """Turn a patient's key clinical features into a retrieval query."""
    parts = []
    cp = row.get("cp")
    if _is_valid(cp) and int(cp) in CP_TEXT:
        parts.append(CP_TEXT[int(cp)])
    if row.get("exang") == 1:
        parts.append("exercise-induced angina")
    if _is_valid(row.get("oldpeak")) and float(row["oldpeak"]) >= 1.5:
        parts.append("ST depression on exercise ECG")
    if _is_valid(row.get("chol")) and float(row["chol"]) >= 240:
        parts.append("high cholesterol")
    if _is_valid(row.get("trestbps")) and float(row["trestbps"]) >= 140:
        parts.append("high blood pressure")
    if row.get("fbs") == 1:
        parts.append("high fasting blood sugar diabetes")
    if not parts:
        parts.append("risk factors for coronary heart disease")
    return "heart disease risk " + " ".join(parts)


def summarize_patient_signals(row):
    """Return human-readable clinical observations for a patient record."""
    signals = []
    if _is_valid(row.get("age")):
        signals.append(f"Age {int(round(float(row['age'])))}")
    cp = row.get("cp")
    if _is_valid(cp) and int(cp) in CP_TEXT:
        signals.append(CP_TEXT[int(cp)])
    if _is_valid(row.get("trestbps")) and float(row["trestbps"]) >= 140:
        signals.append(f"elevated resting BP ({int(round(float(row['trestbps'])))} mmHg)")
    if _is_valid(row.get("chol")) and float(row["chol"]) >= 240:
        signals.append(f"high cholesterol ({int(round(float(row['chol'])))} mg/dL)")
    if row.get("fbs") == 1:
        signals.append("elevated fasting blood sugar (>120 mg/dL)")
    if row.get("exang") == 1:
        signals.append("exercise-induced angina present")
    if _is_valid(row.get("oldpeak")) and float(row["oldpeak"]) >= 1.5:
        signals.append(f"ST depression oldpeak={float(row['oldpeak']):.1f}")
    missing_cols = [k for k, v in row.items() if k not in ("site", "num", "target") and not _is_valid(v)]
    if missing_cols:
        signals.append(f"missing inputs: {', '.join(missing_cols)}")
    return signals


def _extract_relevant_sentences(chunks, max_sentences=3):
    """Pick top informative sentences directly from retrieved chunks (zero hallucination)."""
    sentences = []
    for chunk in chunks:
        raw_sents = re.split(r"(?<=[.!?])\s+", chunk["text"].strip())
        for s in raw_sents:
            s_clean = " ".join(s.split())
            if len(s_clean) >= 35:
                sentences.append((chunk["id"], s_clean))
                break
        if len(sentences) >= max_sentences:
            break
    return sentences


def generate_explanation(prediction_label, confidence, abstained, row,
                         retrieved_chunks, use_llm=False):
    """Generate an evidence-grounded explanation strictly conditioned on ML output & retrieved docs.

    Never modifies the underlying ML prediction or abstention decision.
    """
    signals = summarize_patient_signals(row)
    signal_text = "; ".join(signals) if signals else "standard clinical attributes"

    if abstained:
        lines = [
            f"Status: ABSTAINED (model confidence {confidence:.2f} is below the safety threshold).",
            f"Observed profile: {signal_text}.",
            "Guidance: The model declined to emit a risk classification due to high uncertainty. "
            "Refer to a qualified clinician for evaluation.",
        ]
        if retrieved_chunks:
            refs = ", ".join(f"[{c['id']}]" for c in retrieved_chunks)
            lines.append(f"Related reference passages: {refs}")
        lines.append("Disclaimer: Research and educational prototype only. Not a medical diagnosis.")
        return "\n".join(lines)

    evidence = _extract_relevant_sentences(retrieved_chunks, max_sentences=3)
    if use_llm and os.getenv("OPENAI_API_KEY") and retrieved_chunks:
        try:
            from openai import OpenAI
            client = OpenAI()
            context = "\n".join(f"[{c['id']}] {c['text']}" for c in retrieved_chunks)
            prompt = (
                "You are a clinical-literature assistant. Explain the ML model's output in 3 concise sentences "
                "using ONLY the retrieved medical passages below. Cite chunk IDs like [source#0]. "
                "Do not alter the model prediction or diagnose the patient.\n\n"
                f"ML Prediction: {prediction_label} (confidence {confidence:.2f})\n"
                f"Patient signals: {signal_text}\n\n"
                f"Retrieved context:\n{context}"
            )
            resp = client.chat.completions.create(
                model=os.getenv("SHIFTGUARD_LLM_MODEL", "gpt-4o-mini"),
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            llm_text = resp.choices[0].message.content.strip()
            return (
                f"Prediction: {prediction_label} (confidence {confidence:.2f})\n"
                f"Observed profile: {signal_text}\n\n"
                f"{llm_text}\n\n"
                "Disclaimer: Research and educational prototype only. Not a medical diagnosis."
            )
        except Exception:
            pass  # Fall back cleanly to deterministic extractive evidence summary

    ev_lines = [f"  - [{cid}] {sent}" for cid, sent in evidence]
    lines = [
        f"Prediction: {prediction_label} (confidence {confidence:.2f})",
        f"Observed profile: {signal_text}",
        "Evidence-grounded medical context:",
        *(ev_lines or ["  - No matching passages retrieved."]),
        "Disclaimer: Research and educational prototype only. Not a medical diagnosis.",
    ]
    return "\n".join(lines)
