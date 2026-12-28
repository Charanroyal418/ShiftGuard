# ShiftGuard — System Architecture

## 1. End-to-End Pipeline & Runtime Flow

```mermaid
flowchart TD
    D["Open-Access Datasets (UCI, Z-Alizadeh, PTB-XL+, UCI Echo)"] --> P["Phase 3 Preprocessing (data_processing/)"]
    P -->|"Train-only fit ColumnTransformer + disjoint splits"| M["Phase 4 & Optimization (model_training/, model_optimization/)"]
    M -->|"Saved ShiftGuardModelBundle (.joblib)"| R["Phase 5 Reliability Engine (reliability_experiments/)"]
    R -->|"Calibrator + Mahalanobis OOD + Conformal + Abstention"| API["FastAPI v1 Backend (backend/app/)"]
    M -->|"Saved Estimator + Background"| X["Phase 6 SHAP Engine (explainability/)"]
    X --> API
    E["Europe PMC Open-Access Corpus (19 docs / 152 chunks)"] --> RAG["Phase 7 Hybrid BM25 + FAISS RAG (rag/)"]
    RAG --> API
    API -->|"REST JSON over HTTP"| UI["React 18 + TypeScript + Tailwind Workbench (frontend/)"]
```

---

## 2. Backend Module Layout (`backend/app/`)

- `core/config.py`: Pydantic `BaseSettings` loading `.env` (`APP_ENV`, `DATABASE_URL`, `CORS_ORIGINS`, `SAVED_MODELS_DIR`, `EVIDENCE_INDEX_DIR`, `MAX_REQUEST_BYTES`, `RATE_LIMIT_PER_MINUTE`, optional external LLM flags).
- `core/middleware.py`: `SafeguardMiddleware` enforcing request body size cap (`262144` bytes) and per-client sliding-window rate limits (`120` req/min).
- `core/errors.py` & `core/logging_config.py`: Structured JSON/HTTP error handling with `request_id` correlation and zero clinical-payload operational logging.
- `services/registry.py` (`ShiftGuardRegistry`): Loads Phase 4 `ShiftGuardModelBundle`, Phase 5 `ReliabilityEngine`, Phase 6 `ExplanationEngine`, and Phase 7 `EvidenceRetriever` once during FastAPI `lifespan` startup (zero retraining during requests).
- `services/prediction_service.py`: Orchestrates single and batch inference (`max_batch_size = 32`), running preprocessing validation -> calibrated probability -> entropy -> OOD check -> quality check -> abstention gate (`ACCEPTED`, `ABSTAINED`, `INVALID_INPUT`), optional SHAP explanation, and optional decoupled RAG context.
- `services/rag_service.py`: Executes BM25 + `all-MiniLM-L6-v2` FAISS retrieval with out-of-corpus rejection, extractive sentence verification, and acute emergency keyword warnings.
- `services/schema_builder.py`: Dynamically generates typed input form schemas (`GET /api/v1/models/{id}/schema`), reads frozen model evaluation reports (`GET /api/v1/models/{id}/performance`), and loads Phase 6 global SHAP summaries (`GET /api/v1/models/{id}/global-explanation`).

---

## 3. Frontend Module Layout (`frontend/src/`)

- `api/client.ts`: Typed `fetch` wrapper with `AbortController` timeout (`20,000 ms`), structured `ApiClientError`, and relative `/api/v1` proxy routing (`vite.config.ts`) or `VITE_API_BASE_URL`.
- `context/SessionContext.tsx`: Memory-only React state for session assessment history (never writes clinical inputs to `localStorage`/`sessionStorage`, includes manual clear control).
- `pages/` (9 routed views via `react-router-dom` + `@tanstack/react-query`):
  1. `OverviewPage.tsx` (`/`)
  2. `ClinicalAssessmentPage.tsx` (`/assess`)
  3. `DifferentialResearchPage.tsx` (`/differential`)
  4. `ReliabilityAnalysisPage.tsx` (`/reliability`)
  5. `ExplainabilityPage.tsx` (`/explainability`)
  6. `EvidenceExplorerPage.tsx` (`/evidence`)
  7. `ModelPerformancePage.tsx` (`/performance`)
  8. `ResearchReportsPage.tsx` (`/reports`)
  9. `SystemStatusPage.tsx` (`/system`)

---

## 4. Scientific Separation Principles

1. **Inference vs. Literature Decoupling:** `rag/` retrieval never alters prediction scores, overrides OOD/entropy abstention, or fabricates missing test values.
2. **Unsupported Task Enforcement:** `acute_mi_vs_panic_attack` (`blocked_clinical_data_required`) and `echonet_dynamic_lvef` (`deferred`) are explicitly enforced in `model_training/task_registry.py` (`BlockedTaskError`) and `ShiftGuardRegistry` (`ResourceNotReadyError`).
3. **Train/Validation/Test Isolation:** Calibrators fit on training OOF; OOD quantiles, entropy abstention cutoffs, and decision thresholds tune strictly on `validation`; held-out `test` splits and external cohorts never guide model or threshold selection.
