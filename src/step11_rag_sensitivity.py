import warnings
warnings.filterwarnings("ignore")

import os
import itertools
import numpy as np
import pandas as pd
from rag import Index, load_docs

os.makedirs("results", exist_ok=True)

# (question, keywords). A retrieved chunk counts as correct if its file
# name contains ANY keyword. Edit questions to match your real files.
QUERIES = [
    # angina
    ("What does chest tightness when climbing stairs suggest?", ["angina"]),
    ("What is the difference between stable and unstable angina?", ["angina"]),
    ("Which treatments are used when the heart muscle gets too little blood?", ["angina"]),
    ("Why does chest discomfort sometimes go away with rest?", ["angina"]),
    # chest pain
    ("What are the possible causes of pain in the chest?", ["chest_pain"]),
    ("When is chest pain an emergency?", ["chest_pain"]),
    ("Can stomach problems cause chest pain?", ["chest_pain"]),
    ("Which symptoms with chest pain need a call to emergency services?", ["chest_pain"]),
    # stress test
    ("How is heart fitness checked on a treadmill?", ["stress_test"]),
    ("Why do doctors monitor the heart while I exercise?", ["stress_test"]),
    ("What preparation is needed before an exercise heart test?", ["stress_test"]),
    ("What does an abnormal exercise test result mean?", ["stress_test"]),
    # ECG
    ("How is the electrical activity of the heart recorded?", ["ecg", "electro"]),
    ("What are the sticky patches on the skin used for in a heart test?", ["ecg", "electro"]),
    ("Can a heart tracing show an old heart attack?", ["ecg", "electro"]),
    ("Does an ECG hurt?", ["ecg", "electro"]),
    # prevention / risk factors
    ("Which risk factors can a person not change?", ["prevent"]),
    ("How much sleep should adults get for heart health?", ["prevent"]),
    ("How does diabetes affect the heart?", ["prevent"]),
    ("How much alcohol is considered safe for men and women?", ["prevent"]),
    ("Which family history raises the risk of early heart disease?", ["prevent"]),
    ("Why does being overweight raise heart risk?", ["prevent"]),
    # HHS short page
    ("Can high blood pressure and cholesterol exist without symptoms?", ["hhs", "prevent"]),
    ("How much can controlling risks reduce heart attack or stroke risk?", ["hhs"]),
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
    idx = Index(backend=backend, size=size, overlap=overlap)
    ranks = []
    for q, kws in QUERIES:
        res = idx.search(q, k=max(KS))
        rank = next((i + 1 for i, r in enumerate(res)
                     if any(kw in r["source"] for kw in kws)), None)
        ranks.append(rank)
    for k in KS:
        hits = [r is not None and r <= k for r in ranks]
        mrr = [1 / r if (r is not None and r <= k) else 0 for r in ranks]
        rows.append(dict(backend=backend, chunk_size=size, overlap=overlap, k=k,
                         n_chunks=len(idx.chunks),
                         hit_at_k=round(np.mean(hits), 3),
                         mrr=round(np.mean(mrr), 3)))
    print("Done", backend, size, overlap)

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