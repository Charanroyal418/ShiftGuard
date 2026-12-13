import warnings
warnings.filterwarnings("ignore")

from load_data import load_all
from pipeline import FEATURES
from kernel_svm import load_llm_weights, make_weighted_svm
from rag import Index, patient_query, generate_explanation

THRESHOLD = 0.70          # abstain below this confidence

_, w_llm, _ = load_llm_weights("data/raw/llm_ratings.json", FEATURES)
data = load_all()
train = data[data["site"] != "va"]
test_df = data[data["site"] == "va"].head(8)

model = make_weighted_svm("fixed", fixed=w_llm, probability=True).fit(
    train[FEATURES], train["target"]
)
proba = model.predict_proba(test_df[FEATURES])[:, 1]

index = Index(backend="tfidf", size=200, overlap=40, use_faiss=True)
print(
    f"Index: {len(index.chunks)} chunks from "
    f"{len(set(c['source'] for c in index.chunks))} documents "
    f"(engine={index.vector_engine})\n"
)

for idx_num, ((_, row), p) in enumerate(zip(test_df.iterrows(), proba), start=1):
    conf = max(p, 1 - p)
    label = "elevated heart disease risk" if p >= 0.5 else "lower heart disease risk"
    abstained = conf < THRESHOLD
    row_dict = row.to_dict()
    q = patient_query(row_dict)
    hits = index.search(q, k=2)

    print(f"--- Patient #{idx_num} ---")
    if not abstained:
        print("Query:", q)
    print(generate_explanation(label, conf, abstained, row_dict, hits, use_llm=False))
    print()
