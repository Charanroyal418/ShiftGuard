import warnings
warnings.filterwarnings("ignore")

import os
import itertools
import numpy as np
import pandas as pd
from rag import Index, load_docs

os.makedirs("results", exist_ok=True)

# (question, keywords). A retrieved chunk counts as correct if its file
# name contains ANY keyword. Every query maps to the real files in data/docs/.
QUERIES = [
    # medlineplus_angina.txt
    ("What causes angina chest pain or pressure?", ["angina"]),
    ("What is the difference between stable, unstable, and variant angina?", ["angina"]),
    ("Which angina type is most dangerous and does not go away with rest?", ["angina"]),
    ("What is coronary artery disease plaque buildup?", ["angina", "cholesterol"]),
    # medlineplus_cholesterol.txt
    ("What is the difference between LDL bad cholesterol and HDL good cholesterol?", ["cholesterol"]),
    ("What total cholesterol, LDL, and HDL levels are considered healthy for adults?", ["cholesterol"]),
    ("How often should adults get a cholesterol lipid panel blood test?", ["cholesterol"]),
    ("How do triglycerides and VLDL relate to atherosclerosis and plaque?", ["cholesterol"]),
    # cdc_prevention.txt
    ("How much weekly moderate-intensity physical activity is recommended for adults?", ["cdc_prevention"]),
    ("How can diet, sodium reduction, and limiting saturated fat prevent heart disease?", ["cdc_prevention"]),
    ("How does cigarette smoking affect heart disease risk and quitting?", ["cdc_prevention", "risk_factors"]),
    ("How often should blood pressure and cholesterol be checked by a health care team?", ["cdc_prevention"]),
    # medlineplus_risk_factors.txt
    ("How many hours of sleep per night should adults get, and how does sleep apnea affect the heart?", ["risk_factors"]),
    ("What are the recommended daily alcohol limits for men and women to avoid high blood pressure?", ["risk_factors"]),
    ("How does diabetes affect heart disease risk and blood vessels?", ["risk_factors", "cdc_prevention"]),
    ("How do stress and the DASH diet influence blood pressure and heart health?", ["risk_factors"]),
    # hhs_risks.txt
    ("Can high blood pressure and high cholesterol exist without symptoms?", ["hhs"]),
    ("How much can controlling preventable risks reduce heart attack or stroke risk?", ["hhs"]),
    ("How many heart attacks and strokes happen each year in the United States?", ["hhs"]),
    ("Which groups have higher rates of high blood pressure or stroke risk?", ["hhs"]),
    # medlineplus_prevent.txt
    ("Which heart disease risk factors can be changed versus those that cannot?", ["medlineplus_prevent", "hhs"]),
]

docs = load_docs()
print("Documents found:", len(docs))
for k, v in docs.items():
    print(f"  {k}: {len(v.split())} words")
unmatched = [q for q, kws in QUERIES
             if not any(any(kw in n for kw in kws) for n in docs)]
if unmatched:
    print("\nWARNING: no file matches the keywords for:")
    for q in unmatched:
        print("  -", q)

SIZES = [50, 100, 200, 400]      # words per chunk
OVERLAPS = [0, 25]
KS = [1, 3, 5]
BACKENDS = ["tfidf"]
try:
    import sentence_transformers   # noqa: F401
    BACKENDS.append("sbert")
except Exception:
    print("\nsentence-transformers not installed: testing tfidf only")

rows = []
for backend, size, overlap in itertools.product(BACKENDS, SIZES, OVERLAPS):
    idx = Index(backend=backend, size=size, overlap=overlap, use_faiss=True)
    ranks = []
    for q, kws in QUERIES:
        res = idx.search(q, k=max(KS))
        rank = next((i + 1 for i, r in enumerate(res)
                     if any(kw in r["source"] for kw in kws)), None)
        ranks.append(rank)
    for k in KS:
        hits = [r is not None and r <= k for r in ranks]
        mrr = [1 / r if (r is not None and r <= k) else 0 for r in ranks]
        rows.append(dict(backend=backend, vector_engine=idx.vector_engine,
                         chunk_size=size, overlap=overlap, k=k,
                         n_chunks=len(idx.chunks),
                         hit_at_k=round(np.mean(hits), 3),
                         mrr=round(np.mean(mrr), 3)))
    print("Done", backend, size, overlap, f"(engine={idx.vector_engine})")

res = pd.DataFrame(rows)
res.to_csv("results/step11_rag_sensitivity_real.csv", index=False)

pd.set_option("display.width", 200)
print("\n=== HIT@K BY CHUNK SIZE (overlap averaged) ===")
print(res.groupby(["backend", "chunk_size", "k"])["hit_at_k"].mean().unstack().round(3))
print("\n=== MRR (k = 5) BY CHUNK SIZE AND OVERLAP ===")
print(res[res["k"] == 5].groupby(["backend", "chunk_size", "overlap"])["mrr"].mean().unstack().round(3))
print("\n=== NUMBER OF CHUNKS ===")
print(res[res["k"] == 1].pivot_table(index=["backend", "chunk_size"],
                                     columns="overlap", values="n_chunks"))
print("\n=== TOP 5 SETTINGS ===")
print(res.sort_values(["mrr", "hit_at_k"], ascending=False).head(5).to_string(index=False))
