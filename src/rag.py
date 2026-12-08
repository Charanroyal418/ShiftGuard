import os, glob
import numpy as np


def load_docs(folder="data/docs"):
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
    """backend: 'tfidf' (no install needed) or 'sbert' (sentence-transformers)."""

    def __init__(self, backend="tfidf", size=200, overlap=40,
                 folder="data/docs", model_name="all-MiniLM-L6-v2"):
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
            self.matrix = self.vec.fit_transform(texts)
        elif backend == "sbert":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.matrix = self.model.encode(texts, normalize_embeddings=True)
        else:
            raise ValueError(backend)

    def search(self, query, k=3):
        if self.backend == "tfidf":
            q = self.vec.transform([query])
            sims = (self.matrix @ q.T).toarray().ravel()
        else:
            q = self.model.encode([query], normalize_embeddings=True)
            sims = self.matrix @ q[0]
        top = np.argsort(-sims)[:k]
        return [{**self.chunks[i], "score": round(float(sims[i]), 3)} for i in top]


CP_TEXT = {1: "typical angina chest pain", 2: "atypical angina chest pain",
           3: "non-anginal chest pain", 4: "asymptomatic no chest pain symptoms"}


def patient_query(row):
    """Turn a patient's key features into a search question."""
    parts = []
    if row.get("cp") in CP_TEXT:
        parts.append(CP_TEXT[row["cp"]])
    if row.get("exang") == 1:
        parts.append("exercise-induced angina")
    if row.get("oldpeak") == row.get("oldpeak") and row["oldpeak"] >= 1.5:
        parts.append("ST depression on exercise ECG")
    if row.get("chol") == row.get("chol") and row["chol"] >= 240:
        parts.append("high cholesterol")
    if row.get("trestbps") == row.get("trestbps") and row["trestbps"] >= 140:
        parts.append("high blood pressure")
    if row.get("fbs") == 1:
        parts.append("high fasting blood sugar diabetes")
    if not parts:
        parts.append("risk factors for coronary heart disease")
    return "heart disease risk " + " ".join(parts)