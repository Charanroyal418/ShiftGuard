# ShiftGuard Project Status

| Phase | Title | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Project Foundation | **Completed (Verified)** | Modular directory structure, FastAPI + Pydantic + SQLAlchemy core, centralized logging/errors, React + TypeScript + Vite + Tailwind scaffold, `.env.example`, `.gitignore`, `README.md`, Phase 1 tests. |
| **Phase 2** | Dataset Research, Discovery & Validation | **Completed (Verified Downloads, Audits & Prep)** | Downloaded, SHA-256 verified, audited (`validation_summary.json`), and prepared UCI Heart Disease (ID 45: 920 rows), UCI Z-Alizadeh Sani (ID 412: 303 rows), PTB-XL + PTB-XL+ (21,799 ECGs / 18,869 patients), and UCI Echocardiogram (ID 38: 131 rows + 1 malformed row quarantined). |
| **Phase 3** | Heart Disease, ECG & ECHO Preprocessing | **Completed (Verified 6 Bundles & Leakage-Free Splits)** | Leakage-free model-ready splits, `preprocessor.joblib` artifacts, `reports/phase3/phase3_data_quality_report.{md,json}`, and 13 diagnostic PNG plots across all 6 cohorts. |
| **Phase 4** | ML Training, Tuning & Baseline Evaluation | **Completed (Verified 6 Supported Tasks)** | Trained & evaluated `heart_disease_cleveland`, `heart_disease_multisite`, `heart_disease_harmonized_external`, `z_alizadeh_sani_cad`, `ecg_abnormality_ptbxl`, and `echo_post_mi_survival_baseline`; documented `acute_mi_vs_panic_attack` (`BLOCKED — CLINICAL DATA REQUIRED`) and `echonet_dynamic_lvef` (`deferred`). |
| **Phase 5** | Reliability, Calibration, OOD, Robustness & Selective Prediction | **Completed (Verified `ReliabilityEngine`)** | Calibration comparison (Platt/Temp/Isotonic/Uncalibrated), entropy, Ledoit-Wolf Mahalanobis + IsolationForest OOD, split conformal prediction, missingness/shift robustness tests, and selective abstention policies (`ReliabilityEngine`). |
| **Phase 6** | Explainable AI (XAI) | **Completed (Verified `ExplanationEngine` & Reports)** | Implemented `TreeExplainer` / `LinearExplainer` / `PermutationExplainer` adapters (`explainability/`), transformed-to-original grouped attribution mapping, quality/faithfulness evaluator, `reports/phase6/phase6_xai_report.{md,json}`, and XAI plots. |
| **Phase 7** | Backend API, Evidence Retrieval & RAG | **Completed (Verified `38/38` Pytest & RAG Eval)** | FastAPI v1 API (`backend/`), Europe PMC acquisition (`19` open-access articles, `152` chunks), hybrid BM25 + FAISS (`sentence-transformers/all-MiniLM-L6-v2`) retrieval (`Recall@5=1.0`, `MRR@5=0.8889`, `OOC Rejection=1.0`), citation verification (`Citation Validity=1.0`), and acute safety gates. |
| **Phase 8** | ShiftGuard Frontend & Research Dashboard | **Implemented (Build Verified; Final Vitest Run Pending)** | React 18 + TypeScript + Vite + Tailwind + Recharts + TanStack Query + React Router workbench (`frontend/`) with all 9 pages, read-only schema/performance/XAI API endpoints, privacy-safe memory-only sessions, and Vitest test suite. |

---

## Critical Clinical Boundaries
- **Heart Attack vs. Panic Attack Classifier:** Remains **UNSUPPORTED_TASK / BLOCKED — CLINICAL DATA REQUIRED** because no open dataset pairs clinician-adjudicated AMI and panic attack labels with serial troponin timestamps.
- **Emergency Safety:** ShiftGuard is strictly an academic research prototype — never a diagnostic tool or emergency triage replacement.
