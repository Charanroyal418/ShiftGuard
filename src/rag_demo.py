import warnings
warnings.filterwarnings("ignore")

import numpy as np
from load_data import load_all
from pipeline import FEATURES, make_logreg
from rag import Index, patient_query

THRESHOLD = 0.70          # abstain below this confidence

data = load_all()
train = data[data["site"] != "va"]
test_df = data[data["site"] == "va"].head(8)

model = make_logreg().fit(train[FEATURES], train["target"])
proba = model.predict_proba(test_df[FEATURES])[:, 1]

index = Index(backend="tfidf", size=200, overlap=40)
print(f"Index: {len(index.chunks)} chunks from "
      f"{len(set(c['source'] for c in index.chunks))} documents\n")

for (_, row), p in zip(test_df.iterrows(), proba):
    conf = max(p, 1 - p)
    label = "disease risk" if p >= 0.5 else "low risk"
    print(f"Patient: predicted {label}, confidence {conf:.2f}")
    if conf < THRESHOLD:
        print("  -> NOT SURE: abstain, please see a clinician.\n")
        continue
    q = patient_query(row.to_dict())
    print("  Query:", q)
    for r in index.search(q, k=2):
        print(f"  [{r['id']}] score {r['score']}: {r['text'][:160]}...")
    print()
print("Research and educational use only. Not a medical diagnosis.")