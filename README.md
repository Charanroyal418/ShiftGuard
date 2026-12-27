# ShiftGuard

**Explainable, Reliability-Aware Cardiac Prediction and Clinical Research Platform**

> **Research Disclaimer:** ShiftGuard is an academic research prototype. It is **not** a clinically validated diagnostic system and does **not** hold regulatory approval. It must never be used to diagnose cardiovascular disease, rule out a heart attack, classify panic attacks, or replace emergency medical care.

---

## Current Status: Phase 8 — Full-Stack Research Platform

- **Phases 2–6:** Real open-access dataset ingestion (`UCI Heart Disease`, `Z-Alizadeh Sani`, `PTB-XL+`, `UCI Echocardiogram`), leakage-free preprocessing, trained models across 6 supported tasks, Phase 5 calibration/OOD/conformal abstention, and Phase 6 SHAP explainability (`saved_models/`, `reports/`).
- **Phase 7:** Modular FastAPI v1 backend (`backend/`), Europe PMC evidence acquisition (`datasets/evidence/`), hybrid BM25 + FAISS retrieval (`rag/`), and citation-verified RAG pipeline ([phase_7.md](docs/phase_7.md)).
- **Phase 8:** Responsive React + TypeScript + Vite + Tailwind CSS + Recharts research workbench (`frontend/`) integrated directly with the FastAPI backend.

---

## Supported & Blocked Prediction Tasks

| Task ID | Model Family | Status | Notes |
| :--- | :--- | :--- | :--- |
| `heart_disease_cleveland` | `random_forest` | `supported` | Chronic angiographic CAD (`num > 0`), `n=303` (`train=212 / val=45 / test=46`) |
| `heart_disease_multisite` | `logistic_regression` | `supported` | Multi-hospital shift benchmark (Cleveland, Hungary, Switzerland, VA Long Beach) |
| `heart_disease_harmonized_external` | `gradient_boosting` | `supported` | 5 harmonized non-invasive variables across cohorts |
| `z_alizadeh_sani_cad` | `logistic_regression` | `supported` | Single-hospital cohort (`n=303`) with clinical, lab, and echo features |
| `ecg_abnormality_ptbxl` | `xgboost` | `supported` | Structured 12-lead ECG intervals/ST-T amplitudes (`PTB-XL+`; raw WFDB waveforms deferred) |
| `echo_post_mi_survival_baseline` | `decision_tree` | `exploratory_low_sample` | Small labeled echo cohort (`n=74`; high evaluation variance) |
| `echonet_dynamic_lvef` | `None` | `deferred` | Deferred pending Stanford AIMI DUA approval & video archive |
| `acute_mi_vs_panic_attack` | `None` | `blocked_clinical_data_required` | **Blocked:** No clinically adjudicated paired AMI vs. panic dataset exists |

---

## Project Directory Structure

```text
shiftguard/
├── backend/                  # FastAPI v1 API (routers, services, schemas, safeguards)
│   └── app/
│       ├── core/             # Settings, structured logging, errors, payload/rate middleware
│       ├── routers/          # /health, /system, /tasks, /models, /predict, /explain, /rag
│       ├── schemas/          # Pydantic v2 request/response contracts
│       └── services/         # Registry, prediction orchestration, RAG service, schema builder
├── frontend/                 # React 18 + TypeScript + Vite + Tailwind + Recharts + TanStack Query
│   ├── src/
│   │   ├── api/              # Centralized typed API client with timeout & error handling
│   │   ├── components/       # AppLayout, Sidebar, TopBar, AssessmentForm, Charts, Evidence, Reports
│   │   ├── context/          # Memory-only SessionContext (never persists clinical inputs)
│   │   ├── pages/            # Overview, Assessment, Differential, Reliability, XAI, Evidence, Performance, Reports, Status
│   │   ├── test/             # Vitest + Testing Library test suite
│   │   └── types/            # Strict TypeScript interfaces matching FastAPI schemas
├── configs/                  # Phase 3–7 reproducible JSON configurations & RAG eval benchmark
├── data_processing/          # Leakage-free cohort splitting, feature engineering & cleaning
├── datasets/                 # Raw/processed clinical data, evidence corpus & BM25/FAISS index
├── explainability/           # Phase 6 SHAP adapters, grouped mapping & quality evaluator
├── model_training/           # Phase 4 task registry & model bundle serialization
├── rag/                      # Phase 7 Europe PMC acquisition, chunking, BM25+FAISS & citation verification
├── reliability_experiments/  # Phase 5 calibration, Mahalanobis OOD, conformal sets & abstention
├── reports/                  # Frozen Phase 4–7 JSON/Markdown evaluation reports & plots
├── saved_models/             # Trained model, reliability, and XAI artifacts
├── scripts/                  # CLI pipelines for ingestion, training, reliability, XAI & RAG
└── tests/                    # Pytest suites covering Phases 1–7 & Phase 8 API extensions
```

---

## Frontend Architecture & Supported Pages

1. **Overview (`/`)**: Loaded model count, active test ROC-AUC, evidence index status, RAG citation validity, registered tasks table, and in-memory session history.
2. **Clinical Assessment (`/assess`)**: Dynamic `react-hook-form` clinical form driven by `GET /api/v1/models/{task}/schema` (units, descriptions, range validation, blank-to-`null` conversion, clearly labeled synthetic example fixture), displaying predictions, reliability status, local SHAP contributions, and decoupled literature context.
3. **Differential Research (`/differential`)**: Dedicated AMI vs. panic attack module displaying `"Not available – insufficient validated training data"` when unvalidated, missing clinical evidence requirements, and a persistent urgent chest-pain emergency banner.
4. **Reliability Analysis (`/reliability`)**: Live policy gate comparison (`HIGH_UNCERTAINTY`, `OUT_OF_DISTRIBUTION`, `MISSING_REQUIRED_FEATURES`), conformal sets, metric limitations, and Phase 5 policy ablation charts.
5. **Explainability (`/explainability`)**: Recharts horizontal SHAP contribution charts (probability or log-odds scale explicitly labeled, non-causal caveat), feature table, and global grouped SHAP agreement/faithfulness metrics.
6. **Evidence Explorer (`/evidence`)**: Hybrid BM25 + FAISS / extractive RAG research interface with verified `[Ck]` citations, safe plain-text rendering (no raw HTML execution), acute emergency safety triggers, and corpus provenance table.
7. **Model Performance (`/performance`)**: Held-out test vs. validation ROC-AUC, PR-AUC, F1, sensitivity, specificity, 2×2 confusion matrices, Phase 5 calibration curves, and candidate model comparisons.
8. **Research Reports (`/reports`)**: Printable and JSON-exportable in-memory session reports (with explicit history deletion control) plus Phase 7 RAG evaluation metrics.
9. **System Status (`/system`)**: Live API connectivity, loaded model versions, XAI readiness, retrieval index counts, and generation mode.

---

## Environment Variables

- **Backend (`.env` copied from `.env.example`):**
  - `API_HOST=127.0.0.1`, `API_PORT=8000`, `DATABASE_URL=sqlite:///./datasets/shiftguard.db`
  - `CORS_ORIGINS=http://127.0.0.1:5173,http://localhost:5173`
  - `MAX_REQUEST_BYTES=262144`, `MAX_BATCH_SIZE=32`, `RATE_LIMIT_PER_MINUTE=120`
  - `SHIFTGUARD_ALLOW_EXTERNAL_LLM=false`, `SHIFTGUARD_LLM_PROVIDER=none`, `OPENAI_API_KEY=` (optional; retrieval-only extractive mode works without API keys)
- **Frontend (`frontend/.env` copied from `frontend/.env.example`):**
  - `VITE_API_BASE_URL=http://127.0.0.1:8000` (optional when using Vite proxy `/api`)
  - `VITE_API_TIMEOUT_MS=20000`
  - Never place secret credentials or private keys in `VITE_*` variables.

---

## Installation, Startup, Build & Testing Commands (Windows PowerShell)

### 1. Backend Installation & Startup
```powershell
Copy-Item .env.example .env
pip install -r backend\requirements.txt

# Run backend tests (Phases 1–7 + read-only schema/performance endpoints)
python -m pytest tests\ -v

# Start FastAPI backend on localhost:8000 (OpenAPI docs at /docs)
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend Installation, Build, Test & Startup (Second Terminal)
```powershell
Push-Location frontend
npm install

# TypeScript check + production build
npm run build

# Automated Vitest + Testing Library suite
npm test

# Start Vite development server (http://127.0.0.1:5173)
npm run dev
Pop-Location
```

---

## Known Limitations, Safety & Privacy Safeguards

- **Non-Diagnostic Research Scope:** Trained on retrospective public cohorts (`UCI`, `Z-Alizadeh Sani`, `PTB-XL+`, `UCI Echocardiogram`). Metrics on small validation/test splits (`Cleveland n=46`, `UCI Echo n=12`) carry sample-size variance and do not establish clinical utility.
- **Abstention & Emergency Handling:** Predictions exceeding uncertainty, OOD Mahalanobis, or missingness thresholds return `ABSTAINED` / `INVALID_INPUT` with `predicted_class: null`. Literature retrieval (`rag/`) never modifies predictions or overrides abstentions.
- **Privacy by Design:** Clinical inputs are never logged in backend operational logs (`log_safe_inference_event`), never persisted to browser `localStorage`/`sessionStorage`, and never transmitted to external literature or LLM APIs.
