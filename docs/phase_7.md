# ShiftGuard — Phase 7: FastAPI Backend, Evidence Retrieval & RAG

## 1. Overview & Strict Separation Principle

ShiftGuard Phase 7 wraps the frozen Phase 4 models, Phase 5 reliability policies (`ACCEPTED`, `ABSTAINED`, `INVALID_INPUT`, `UNSUPPORTED_TASK`), and Phase 6 SHAP explainability inside a local-first FastAPI backend integrated with an open-access biomedical Retrieval-Augmented Generation (RAG) subsystem.

- **Research Prototype Disclaimer:** Not clinically validated; outputs are experimental and never substitute for medical diagnosis or emergency triage.
- **Non-interference Guarantee:** Evidence retrieval and literature generation strictly never modify model predictions, override abstentions, invent missing input features, or turn SHAP attributions into causal clinical claims.

## 2. Backend Architecture & Endpoints

- Entrypoint: `backend/app/main.py` (`create_app`, `lifespan` model/index startup loading without retraining)
- Configuration & Safeguards: `backend/app/core/config.py`, `backend/app/core/errors.py`, `backend/app/core/middleware.py`, `backend/app/core/logging_config.py`
- Services: `backend/app/services/registry.py`, `prediction_service.py`, `rag_service.py`, `schema_builder.py`
- Routers: `backend/app/routers/system.py`, `models.py`, `prediction.py`, `rag.py`

### Implemented Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health`, `/api/v1/health` | Service health and loaded engine counts |
| `GET` | `/api/v1/system/status` | Module readiness, retrieval index metadata, and generation mode |
| `GET` | `/api/v1/tasks` | Supported, exploratory, deferred, and blocked research tasks |
| `GET` | `/api/v1/models` | Loaded model summaries and versions |
| `GET` | `/api/v1/models/active` | Active loaded model list (`503 model_not_trained` when no models exist) |
| `GET` | `/api/v1/models/{model_id}` | Detailed model metadata, schema summary, threshold, and limitations |
| `GET` | `/api/v1/models/{model_id}/schema` | Typed input schema, units, bounds, categorical options, synthetic example |
| `GET` | `/api/v1/models/{model_id}/performance` | Frozen Phase 4 validation/test metrics and Phase 5 calibration summary |
| `GET` | `/api/v1/models/{model_id}/global-explanation` | Saved Phase 6 global SHAP importance and faithfulness metrics |
| `POST` | `/api/v1/predict` | Single-record prediction, Phase 5 reliability gates, optional XAI & literature |
| `POST` | `/api/v1/predict/batch` | Bounded batch prediction (`max_batch_size=32`) with per-record error isolation |
| `POST` | `/api/v1/reliability/evaluate` | Uncertainty, Mahalanobis OOD, conformal set, and policy threshold details |
| `POST` | `/api/v1/explain` | Phase 6 SHAP feature attribution (`403/503` safe withholding on abstentions) |
| `GET` | `/api/v1/evidence/sources` | Indexed evidence provenance manifest (PMID/PMCID/DOI/license/checksum) |
| `POST` | `/api/v1/evidence/search` | Hybrid (BM25 + FAISS RRF), BM25, or dense passage retrieval |
| `POST` | `/api/v1/rag/query` | Evidence-grounded synthesis with inline `[Ck]` citation verification |
| `GET` | `/api/v1/evaluation/rag` | Latest saved Phase 7 retrieval and RAG evaluation metrics |

## 3. Evidence Acquisition, Indexing & Retrieval Evaluation (`RAG-EVAL-3E44DBA2`)

- **Corpus Acquired:** `19` open-access Europe PMC biomedical records (`152` deduplicated section chunks) with stored provenance in `datasets/evidence/evidence_manifest.json` and index artifacts in `datasets/evidence/index/`.
- **Semantic Encoder:** Local `sentence-transformers/all-MiniLM-L6-v2` (384-dim `faiss.IndexFlatIP`, `HF_HUB_OFFLINE=1` enforced when downloads are disabled) fused via Reciprocal Rank Fusion with exact BM25 and stopword/domain relevance gating.
- **Retrieval Benchmark (6 answerable + 2 out-of-corpus held-out queries):**
  - `bm25`: Recall@5 = `0.8333`, Precision@5 = `0.7333`, MRR@5 = `0.8333`, OOC Rejection = `1.0`, Latency = `6.33 ms`
  - `dense`: Recall@5 = `1.0`, Precision@5 = `0.85`, MRR@5 = `0.8889`, OOC Rejection = `1.0`, Latency = `50.78 ms`
  - `hybrid`: Recall@5 = `1.0`, Precision@5 = `0.8167`, MRR@5 = `0.8889`, OOC Rejection = `1.0`, Latency = `20.73 ms`
- **RAG Answer & Safety Evaluation (`n=8` eval items; `2` separate dev items):**
  - Citation Validity Rate: `1.0` | Citation Support Rate: `1.0` | Unsupported Claim Rate: `0.0`
  - Appropriate Abstention Accuracy: `1.0` | Emergency Safety Notice Accuracy: `1.0` | Keyword Completeness: `0.7083`

## 4. Operational, Privacy & Clinical Safety Safeguards

- Localhost default binding (`127.0.0.1:8000`), configurable request byte cap (`262144` bytes -> HTTP `413`), batch limit (`32` -> HTTP `413`), per-minute rate limit, and structured request ID logging (`X-Request-ID`) excluding raw clinical inputs and secrets.
- Prompt-injection wrapping (`<untrusted_reference_material>`), hallucinated citation removal (`[UNVERIFIED_CITATION_REMOVED]`), retrieval-only local extractive mode by default (no paid API key required), and immediate non-blocking emergency chest pain safety notice before synthesis.
- `acute_mi_vs_panic_attack` remains strictly `UNSUPPORTED_TASK` (`blocked_clinical_data_required`).
