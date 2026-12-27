# ShiftGuard Phase 7 — Retrieval & RAG Evaluation Report

- **Eval ID:** `RAG-EVAL-3E44DBA2` | **Mode:** `quick` | **Documents:** `19` | **Chunks:** `152`
- **Semantic Backend:** `sentence_transformers` (`loaded:sentence-transformers/all-MiniLM-L6-v2`)

## 1. Retrieval Benchmark Comparison

| Method | Recall@k | Precision@k | MRR@k | OOC Rejection Rate | Mean Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.8333 | 0.7333 | 0.8333 | 1.0 | 6.33 |
| `dense` | 1.0 | 0.85 | 0.8889 | 1.0 | 50.78 |
| `hybrid` | 1.0 | 0.8167 | 0.8889 | 1.0 | 20.73 |

## 2. End-to-End RAG Citation & Safety Evaluation

- **Held-out Eval Questions:** `8` (Dev items kept separate: `2`)
- **Citation Validity Rate:** `1.0`
- **Citation Support Rate:** `1.0`
- **Unsupported Claim Rate:** `0.0`
- **Appropriate Abstention Accuracy:** `1.0`
- **Emergency Safety Gate Accuracy:** `1.0`
- **Answer Completeness Rate (keyword coverage):** `0.7083`
