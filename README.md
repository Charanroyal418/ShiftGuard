# ShiftGuard

**Explainable, Reliability-Aware Cardiac Prediction and Clinical Research Platform**

> **Research Disclaimer:** ShiftGuard is an academic research prototype. It is **not** a clinically validated diagnostic system and holds **no** regulatory approval. It must never be used to diagnose cardiovascular disease, rule out acute myocardial infarction (heart attack), classify panic attacks, or replace professional medical evaluation or emergency care.

---

## Project Scope & Architecture

ShiftGuard integrates:
1. **Data Provenance & Leakage-Free Preprocessing (`data_processing/`):** Real open-access cardiac datasets (`UCI Heart Disease`, `UCI Z-Alizadeh Sani`, `PhysioNet PTB-XL+`, `UCI Echocardiogram`) with strict patient/duplicate separation and train-only `ColumnTransformer` fitting.
2. **ML Training & Optimization (`model_training/`, `model_optimization/`):** Task registry supporting 6 predictive cohorts, plus Optuna/randomized tuning, domain interactions, CatBoost/LightGBM/XGBoost/ensembles, 100 Hz 12-lead ECG waveform modeling (`ptbxl_waveform.py`), Cleveland regression forensics, 4-site Leave-One-Hospital-Out (LOSO), and cross-hospital adaptation (`forensics.py`).
3. **Reliability & Abstention Engine (`reliability_experiments/`):** Probability calibration (Platt, isotonic, temperature scaling), predictive entropy, Ledoit-Wolf Mahalanobis & IsolationForest OOD detection, split conformal sets, and selective abstention (`ACCEPTED` / `ABSTAINED` / `INVALID_INPUT`).
4. **Explainable AI (`explainability/`):** SHAP `TreeExplainer`, `LinearExplainer`, and `PermutationExplainer` adapters mapped back to original clinical feature groups with additivity verification.
5. **FastAPI v1 Backend & Hybrid RAG (`backend/`, `rag/`):** Modular FastAPI routers, Europe PMC open-access retrieval (`19` documents, `152` chunks), hybrid BM25 + FAISS (`all-MiniLM-L6-v2`) search, citation verification, and acute chest-pain safety banners.
6. **React Research Workbench (`frontend/`):** 9-page React 18 + TypeScript + Vite + Tailwind + Recharts + TanStack Query frontend with strict memory-only clinical session handling.

---

## Currently Saved Model Performance Summary (`saved_models/*/selected_model/`)

| Task ID | Model Saved on Disk | Raw Test Acc | Default `0.50` Acc | Balanced Acc | Sensitivity | Specificity | ROC-AUC | Test N |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `z_alizadeh_sani_cad` | `opt_soft_voting_top3` (`opt-v3`) | **89.13%** | 84.78% | 83.10% | 96.97% | 69.23% | 0.9068 | 46 |
| `heart_disease_cleveland` | `random_forest` (`phase4-quick`, restored) | **86.96%** | 84.78% | 86.48% | 80.95% | 92.00% | 0.9067 | 46 |
| `ecg_abnormality_ptbxl` | `ptbxl_xgboost_deep_reg` (`opt-v2`, 279 feat) | **86.94%** | **87.12%** | 87.69% | 81.62% | 93.77% | **0.9500** | 2,198 |
| `heart_disease_harmonized_external` | `gradient_boosting` (`phase4-quick`, restored) | **79.61%** int / **55.12%** Tehran | 78.95% int | 79.66% / 61.65% | 75.32% / 46.30% | 84.00% / 77.01% | **0.8616** / 0.6488 | 152 / 303 |
| `heart_disease_multisite` | `logistic_regression` (`phase4-quick`, restored) | **78.57%** | **79.22%** | 78.97% | 75.58% | 82.35% | 0.9095 | 154 |
| `echo_post_mi_survival_baseline` | `decision_tree` (`phase4-quick`) | **66.67%** | **83.33%** | 75.00% | 100.00% | 50.00% | 0.7813 | 12 |
| `acute_mi_vs_panic_attack` | `None` | — | — | — | — | — | — | Blocked |
| `echonet_dynamic_lvef` | `None` | — | — | — | — | — | — | Deferred |

> Verification Status: **42/42 backend `pytest`**, **`npm run build`**, and **8/8 frontend `vitest`** tests passed; Phase 5 reliability (**97.29%** PTB-XL selective balanced acc @ `56.01%` coverage, **96.35%** Multisite @ `51.95%` coverage) and Phase 6 SHAP explainability (`0.0–1.3e-05` additivity error across all 6 models) are verified complete.

---

## Documentation Index

- [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md) — System & ML pipeline architecture
- [DATASET_DOCUMENTATION.md](DATASET_DOCUMENTATION.md) — Cohort provenance, splits, leakage checks & blocked tasks
- [MODEL_PERFORMANCE_REPORT.md](MODEL_PERFORMANCE_REPORT.md) — Baseline vs. optimized performance, LOSO & cross-hospital Tehran study
- [MODEL_RELIABILITY_REPORT.md](MODEL_RELIABILITY_REPORT.md) — Calibration, OOD, conformal sets, selective balanced accuracy & coverage
- [API_DOCUMENTATION.md](API_DOCUMENTATION.md) — FastAPI v1 endpoints, schemas, privacy & error codes
- [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) — Local PowerShell, Docker Compose & fresh-clone execution steps
- [FINAL_PROJECT_COMPLETION_REPORT.md](FINAL_PROJECT_COMPLETION_REPORT.md) — Verified status, limitations & next verification steps

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Backend environment & tests
Copy-Item .env.example .env
pip install -r backend\requirements.txt
python -m pytest tests\ -v

# 2. Start FastAPI backend (http://127.0.0.1:8000/docs)
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 3. Start React frontend (second terminal, http://127.0.0.1:5173)
Push-Location frontend
npm install
npm run dev
Pop-Location
```
