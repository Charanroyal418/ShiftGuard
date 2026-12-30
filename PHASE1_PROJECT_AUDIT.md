# ShiftGuard — Phase 1 Complete Project, Architecture, Reliability & Bug Audit

> **Phase 1 Scope:** Read-only audit executed without modifying source files, datasets, or saved models. Every finding below comes directly from files inspected in the repository.

---

## 1. Repository Architecture & Structure Inventory

### Top-Level Packages & Directories
- **Backend (`backend/app/`):** Modular FastAPI application (`main.py`), environment configuration (`core/config.py`), error handlers (`core/errors.py`), size/rate-limit middleware (`core/middleware.py`), logging (`core/logging_config.py`), SQLite/SQLAlchemy metadata (`db/database.py`), Pydantic schemas (`schemas/`), 5 API routers (`routers/{system,models,prediction,rag,ami_panic}.py`), and service layer (`services/{registry,prediction_service,rag_service,schema_builder,report_pdf}.py`).
- **Frontend (`frontend/src/`):** React 18 + TypeScript + Vite + Tailwind CSS v3 + React Router v6 + TanStack Query v5 + React Hook Form + Recharts + Vitest/Testing Library dashboard (`App.tsx`, 9 pages in `pages/`, 16 shared components in `components/`, typed client in `api/client.ts`, memory-only `context/SessionContext.tsx`, `utils/plainEnglish.ts`).
- **Data Processing (`data_processing/`):** `audit.py`, `cleaning.py`, `schemas.py`, `splits.py`, `pipeline_utils.py`, `feature_engineering.py`, `tabular_preprocessing.py`, `ecg_preprocessing.py`, `echo_preprocessing.py`, `validation_report.py`.
- **ML Training, Evaluation & Optimization:**
  - `model_training/`: `task_registry.py`, `model_zoo.py`, `imbalance.py`, `trainer.py`, `persistence.py`.
  - `model_evaluation/`: `metrics.py`, `plotting.py`, `reporting.py`.
  - `model_optimization/`: `audit.py`, `feature_transforms.py`, `ptbxl_features.py`, `ptbxl_waveform.py`, `optimizer.py`, `saerens_adaptation.py`, `forensics.py`, `reporting.py`.
- **Reliability & Explainability:**
  - `reliability_experiments/`: `calibration.py`, `uncertainty.py`, `ood.py`, `conformal.py`, `selective_prediction.py`, `robustness.py`, `inference.py`, `reporting.py`.
  - `explainability/`: `shap_adapters.py`, `permutation_importance.py`, `grouped_mapping.py`, `reliability_explainer.py`, `quality_eval.py`, `visualizations.py`, `engine.py`, `reporting.py`.
- **Evidence Retrieval & RAG (`rag/`):** `ingest.py`, `retriever.py`, `citations.py`, `generator.py`, `pipeline.py`, `evaluation.py`.
- **AMI vs. Panic Investigation (`ami_vs_panic/`, `data/ami_vs_panic/`):** `catalog.py`, `downloader.py`, `analyzer.py`, `modeling.py` plus organized `data/ami_vs_panic/{raw,processed,docs,validation}/`.
- **Data, Saved Artifacts & Reports:**
  - `datasets/`: `raw/`, `interim/`, `processed/`, `external/`, `metadata/`, `docs/`, `evidence/` (`19` Europe PMC articles, `152` chunks, BM25+FAISS index), `shiftguard.db`.
  - `saved_models/`: `heart_disease_cleveland`, `heart_disease_multisite`, `heart_disease_harmonized_external`, `ecg_abnormality_ptbxl`, `z_alizadeh_sani_cad`, `echo_post_mi_survival_baseline` (each containing `selected_model/`, `candidates/`, `reliability/`, `explainability/`, and 5 containing `previous_phase4_baseline/`).
  - `reports/`: `phase3/`, `phase4/`, `phase5/`, `phase6/`, `phase7/`, `optimization/`.
- **Configs (`configs/`, 7 files):** `phase3_preprocessing.json`, `phase4_training.json`, `phase5_reliability.json`, `phase6_explainability.json`, `phase7_backend_rag.json`, `phase7_eval_questions.json`, `phase_optimization.json`.
- **Scripts (`scripts/`, 41 files):** Reproducible entrypoints spanning download/validation (`download_datasets.py`, `validate_datasets.py`, `prepare_datasets.py`), Phase 3–7 pipelines (`run_phase3_preprocessing.py` through `run_phase7_pipeline.py`), optimization/restoration (`run_model_optimization.py`, `run_ptbxl_waveforms_only.py`, `restore_stronger_baselines.py`), AMI vs. Panic (`run_ami_panic_pipeline.py`), and `sanitize_paths.py`.
- **Tests (`tests/`, 10 test modules):** Phases 1–8 backend/ML/PDF/RAG/optimization/AMI-panic test suites + 2 frontend Vitest files.
- **Deployment & Dependencies:** `Dockerfile.backend` (Python 3.11-slim), `Dockerfile.frontend` (Node 20 build -> Nginx 1.27 with `/api/` proxy), `docker-compose.yml`, `frontend/nginx.conf`, `frontend/vercel.json`, `backend/requirements.txt`, `requirements-ml-opt.txt`, `.env.example`, `frontend/.env.example`.

---

## 2. FastAPI Endpoint Inventory (22 Routes)

| Router | Endpoints | Notes |
| :--- | :--- | :--- |
| `system.py` | `GET /health`, `GET /api/v1/health`, `GET /api/v1/system/status` | System health, loaded model counts, RAG index status, module list |
| `models.py` | `GET /api/v1/tasks`, `GET /api/v1/models`, `GET /api/v1/models/active`, `GET /api/v1/models/{id}`, `GET /api/v1/models/{id}/schema`, `GET /api/v1/models/{id}/performance`, `GET /api/v1/models/{id}/global-explanation` | Registry metadata, schemas, saved Phase 4/5 metrics, global SHAP |
| `prediction.py` | `POST /api/v1/predict`, `POST /api/v1/predict/batch`, `POST /api/v1/reliability/evaluate`, `POST /api/v1/explain`, `POST /api/v1/reports/assessment/pdf` | Single/batch (`max=32`) inference, reliability, SHAP, A4 PDF report |
| `rag.py` | `GET /api/v1/evidence/sources`, `GET /api/v1/evaluation/rag`, `POST /api/v1/evidence/search`, `POST /api/v1/rag/query` | Europe PMC source catalog, BM25+FAISS hybrid search, extractive citations |
| `ami_panic.py` | `GET /api/v1/ami-panic/overview`, `GET /api/v1/ami-panic/features`, `GET /api/v1/ami-panic/compatibility` | Audited dataset stats, clinical feature parity, compatibility verdict |

---

## 3. Incomplete, Duplicate, Unused, or Outdated Artifacts

1. **Legacy Prototype Directory (`ShiftGuard/`):** Contains early `2026-12-12` scripts (`src/step7_llm.py`, `kernel_loso.py`, `rag_demo.py`, `results/`). Completely unreferenced by active `backend/`, `frontend/`, `tests/`, or Phase 3–7 engines.
2. **Empty Placeholder Package (`cardiac_investigations/`):** Contains only a 67-byte `__init__.py`, checked solely for directory existence in `tests/test_phase1_foundation.py`.
3. **Stale `reports/phase4/experiments.json` vs. Restored Baselines:** `scripts/restore_stronger_baselines.py` restored `random_forest` (`heart_disease_cleveland`) and `gradient_boosting` (`heart_disease_harmonized_external`) into `selected_model/` and `phase4_summary.json`, **but did not update `reports/phase4/experiments.json`**. `schema_builder.load_model_performance_report` reads `model_comparisons` from `experiments.json`, causing the UI Candidate Model table to disagree with the active model.
4. **Documentation Drift:**
   - `PROJECT_STATUS.md` still reports `"38/38 Pytest"` and `"Final Vitest Run Pending"`.
   - `MODEL_RELIABILITY_REPORT.md` lists `z_alizadeh_sani_cad` as `logistic_regression` instead of `soft_voting_ensemble` (`opt-v3-b552a4bf`), and prose at the bottom states `"95.70% on PTB-XL"` while its own table records **`97.29%`** at `56.01%` coverage.
   - `docs/` contains early milestone documents (`docs/API.md`, `phase_4.md`, etc.) superseded by root reports.
5. **Unfinished Optimization Experiments (`reports/optimization/`):** `run_ptbxl_waveforms_only.py` (`SE-ResNet1D` + multimodal fusion) and Iteration-3 PTB-XL (`LightGBM`, `CatBoost`, `Weighted Voting`) halted due to low available RAM (`0.81 GB` free of `8.27 GB`), leaving `before_after_comparison.*`, `ptbxl_waveform_benchmark.json`, `coverage_accuracy_frontier.json`, and `iteration3_deliverables_report.*` absent.
6. **Generated Artifacts Tracked in Workspace:** `frontend/dist/`, `.pytest_cache/`, `catboost_info/`, and `datasets/shiftguard.db` exist locally (ignored by `.gitignore`).

---

## 4. Reliability, Explainability & RAG Technical Audit

### Critical Bugs Found in Reliability, Abstention & PDF Sync
1. **Abstained Predictions Leak Non-Null Probabilities & Raw Scores in API + PDF:**
   - In `reliability_experiments/inference.py` (`L277-294`), when `prediction_status == "ABSTAINED"`, `predicted_class` and `predicted_label` are masked to `None`, **but `calibrated_probability` and `raw_score` remain populated**. Only `"INVALID_INPUT"` and `"UNSUPPORTED_TASK"` clear them.
   - `backend/app/services/prediction_service.py` (`L65-77`, `L259-279`) forwards `model_score` and `calibrated_probability` into `PredictionResponse` and `evaluate_reliability()`, and `explainability/engine.py` (`L257-258`) leaves both non-null on `ABSTAINED`.
   - **Impact on PDF Reports (`backend/app/services/report_pdf.py:134-150`):** While `PredictionResult.tsx` masks `"Not issued"`, `report_pdf.py` formats `prob_text` whenever `pred.get("calibrated_probability") is not None`—causing generated PDFs for `ABSTAINED` assessments to print `"Predicted Probability: XX.X% (raw score: ...)"` directly underneath `"Prediction Withheld"`.
2. **Missing-Data Discrepancy Paths in PDF & Schema Fallbacks:**
   - When required keys are omitted from `features`, `ReliabilityEngine.predict` (`inference.py:155-177`) returns `INVALID_INPUT` early without populating `missing_fraction`, `missing_count`, or `missing_features`. In `report_pdf.py:90-94`, fallback logic checks only keys present in `submitted`, computing `0.0%` missing instead of true omitted-field missingness.
   - Additionally, `qual.get("missing_features") or [...]` treats `[]` as falsy and re-scans `submitted` treating `""` identically to `None` before schema coercion.
   - `ExplainResponse` (`explainability/engine.py:217-273`) omits top-level `input_quality` fields, and `POST /api/v1/reliability/evaluate` has no Pydantic `response_model` (`-> dict`), producing schema asymmetry vs. `PredictionResponse`.
3. **OOD Detection Logical-AND Blind Spot & Weak External Shift Sensitivity:**
   - `OODDetectorBundle.detect` (`reliability_experiments/ood.py:39-49`) sets `is_ood_combined = is_ood_maha & is_ood_iso`. Single-detector triggers only emit `"CAUTION"` in `reliability_explainer.py`, **never abstention**.
   - On genuine external Tehran covariate/definition shift (`heart_disease_harmonized_external`), OOD AUROC is only **`0.5823`** (`TPR_OOD = 0.0264`, missing `97.4%` of shifted external patients), and `conformal_prediction` empirical coverage drops from `0.9211` (ID) to `0.8284` (target `0.90`).
4. **Calibration Degradations on Small Validation Cohorts:**
   - Fitting Platt sigmoid / temperature scaling on small validation splits worsened held-out calibration on `z_alizadeh_sani_cad` (`Brier 0.1064 -> 0.1101`, `ECE 0.1130 -> 0.1439`) and `echo_post_mi_survival_baseline` (`ECE 0.3006 -> 0.3707`).
   - On `echo_post_mi_survival_baseline`, the combined selective policy **worsened** test error risk (`0.3333 -> 0.5000`) by abstaining on 75% of positive survival cases.

### Explainability & RAG Health
- **SHAP (`reports/phase6/phase6_xai_report.md`):** Additivity error `0.0` across 5 tabular/tree/linear models and `1.3e-05` on PTB-XL XGBoost; properly withholds local SHAP on `ABSTAINED`. Note high SHAP-vs-permutation disagreement (`Spearman = -0.2111`) on PTB-XL due to `617` correlated 12-lead ECG pairs.
- **RAG (`reports/phase7/phase7_rag_eval.json`):** `19` open-access Europe PMC documents (`152` chunks), hybrid BM25 + FAISS (`all-MiniLM-L6-v2`) achieves `recall_at_5 = 1.0`, `mrr_at_5 = 0.8889`, `citation_validity_rate = 1.0`, `unsupported_claim_rate = 0.0`, `appropriate_abstention_accuracy = 1.0`, `emergency_safety_notice_accuracy = 1.0`, decoupled cleanly from ML prediction decisions.

---

## 5. Testing & Execution Audit

- **In-Phase Verification Constraint:** During this Phase 1 audit turn, `run_command` could not execute any shell commands (`'C:\Users\Sekar' is not recognized as an internal or external command`).
- **Last Recorded Runs Observed Earlier in Repository Session (`2026-12-30`):**
  - `python scripts\run_ami_panic_pipeline.py`: Completed; audited `mimic_iv_ed_demo` (`222` stays, `2` AMI, `0` strict panic) and `impending_panic_symptoms` (`3,969` person-days, `254` DBP events); blocked cross-cohort pooling and modeling.
  - `python -m pytest tests\ -v`: **46 passed in 229.39s** across all 10 test files (with Deprecation/UserWarnings from `loky` `wmic`, NumPy `2.5` `joblib` shape setter, and sklearn single-class metric checks).
  - `npm run build` (`frontend/`): Passed (`tsc && vite build`, warning on >500 kB single JS chunk `1,126.67 kB`).
  - `npm test` (`frontend/`): **2 passed test files / 9 passed tests**.
  - Live Chrome API check (`2026-12-30` after Uvicorn restart): `GET /api/v1/ami-panic/{overview,features,compatibility}` all returned **HTTP 200**; earlier full 9-route Chrome QA (`2026-12-28`) passed desktop/tablet/mobile checks prior to the latest `DifferentialResearchPage.tsx` AMI-vs-Panic expansion, whereas `http://127.0.0.1:5173` was offline (`ERR_CONNECTION_REFUSED`) during the `2026-12-30` probe.
