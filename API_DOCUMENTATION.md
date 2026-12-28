# ShiftGuard — FastAPI v1 API Documentation

Base URL (local dev): `http://127.0.0.1:8000` (interactive OpenAPI Swagger UI at `/docs`).

---

## 1. System & Readiness Endpoints

- **`GET /health` & `GET /api/v1/health`** -> `HealthResponse`: Returns `status`, `app_name`, `version`, `environment`, `timestamp_utc`, and loaded component counts (`loaded_models`, `xai_ready_tasks`, `retrieval_index_ready`).
- **`GET /api/v1/system/status`** -> `SystemStatusResponse`: Returns database scheme, loaded models count, BM25+FAISS retrieval index metadata (`chunk_count`, `document_count`, `semantic_backend`), generation provider mode (`generation_service_status`), and phase-by-phase module readiness including explicit `disabled_no_paired_data` for `acute_mi_vs_panic_attack`.

---

## 2. Tasks, Models, Schemas, Performance & Global XAI

- **`GET /api/v1/tasks`** -> `list[TaskSummary]`: Lists all registered tasks (6 active + blocked/deferred tasks), modality, load status, and limitations.
- **`GET /api/v1/models`** -> `list[ModelSummary]`: Lists loaded model versions, selected thresholds, and feature counts.
- **`GET /api/v1/models/active`**: Returns loaded model summary or structured error (`model_not_trained`) if empty.
- **`GET /api/v1/models/{model_id}`** -> `ModelDetailResponse`: Returns hyperparameters, label mapping, raw input schema, and limitations.
- **`GET /api/v1/models/{model_id}/schema`**: Dynamically derives typed form fields (`float`, `integer`, `categorical`), clinical bounds, option enums, and a clearly labeled synthetic fixture (`synthetic_example_case`) directly from the saved preprocessor and `feature_dictionary.csv`.
- **`GET /api/v1/models/{model_id}/performance`**: Returns validation metrics, test metrics at selected & default threshold, bootstrap 95% CIs, external validation, candidate comparisons (`experiments.json`), and Phase 5 calibration/OOD/conformal summary (`reports/phase5/`).
- **`GET /api/v1/models/{model_id}/global-explanation`**: Returns saved Phase 6 global grouped SHAP importance and quality/faithfulness metrics.

---

## 3. Prediction, Reliability & Local Explainability Endpoints

- **`POST /api/v1/predict`** (`PredictionRequest` -> `PredictionResponse`)
  - Request fields: `task_id`, optional `model_version`, `features` (dict), `include_explanation` (`bool`), `include_evidence` (`bool`), `top_k_features` (`1..20`), `evidence_top_k` (`1..10`).
  - Response fields: `request_id`, `prediction_status` (`ACCEPTED`, `ABSTAINED`, `INVALID_INPUT`), `predicted_class` (`null` when abstained/invalid), `model_score`, `calibrated_probability`, `uncertainty`, `ood_assessment`, `input_quality`, `abstention_reasons`, optional `explanation` (local SHAP), optional decoupled `evidence`, `limitations`, and `research_use_only: true`.
- **`POST /api/v1/predict/batch`** (`BatchPredictionRequest` -> `BatchPredictionResponse`, max `32` records).
- **`POST /api/v1/reliability/evaluate`** (`ReliabilityEvaluateRequest`): Runs calibration, uncertainty, Mahalanobis/IsolationForest OOD, and missingness checks without explanation overhead.
- **`POST /api/v1/explain`** (`ExplainRequest`): Returns local SHAP feature contributions (explicit probability or log-odds scale) plus optional bounded counterfactual exploration (`include_counterfactual`).

---

## 4. Evidence Retrieval & RAG Endpoints

- **`GET /api/v1/evidence/sources`** -> `EvidenceSourcesResponse`: Lists Europe PMC manifest sources and index metadata.
- **`GET /api/v1/evaluation/rag`**: Returns saved Phase 7 retrieval/citation benchmark (`reports/phase7/phase7_rag_eval.json`).
- **`POST /api/v1/evidence/search`** (`EvidenceSearchRequest` -> `EvidenceSearchResponse`): `query`, `top_k` (`1..15`), `method` (`hybrid`, `bm25`, `dense`).
- **`POST /api/v1/rag/query`** (`RagQueryRequest` -> `RagQueryResponse`): Returns grounded answer with `[Ck]` citation verification (`status`, `evidence_sufficiency`, `citations`, `claim_verification_summary`, `emergency_safety_notice`).

---

## 5. Operational Safeguards & Privacy

- Payload cap `262,144` bytes (`MAX_REQUEST_BYTES`), rate limit `120` requests/min (`RATE_LIMIT_PER_MINUTE`), `30 s` timeout.
- Clinical inputs are never written to operational logs or browser `localStorage` and are rejected cleanly with `ResourceNotReadyError` when targeting `acute_mi_vs_panic_attack` or `echonet_dynamic_lvef`.
