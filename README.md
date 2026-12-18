# ShiftGuard

**LLM-Guided Custom Kernel Learning and RAG-Enhanced Heart Disease Prediction Under Distribution Shift**

> **Disclaimer:** ShiftGuard is an academic research and educational prototype. It is **not** a medical device or clinical diagnostic tool.

---

## Project Overview

ShiftGuard investigates whether combining **clinical feature relevance**, **custom weighted RBF kernels**, **uncertainty-based selective prediction (abstention)**, and **retrieval-augmented medical explanations (RAG + FAISS)** improves the reliability and interpretability of heart disease prediction when patient distributions change.

### Implemented Pipeline & Experiments

- **Multi-Site UCI Evaluation (`src/load_data.py`, `src/evaluate.py`, `src/loso.py`):** Evaluates Logistic Regression, Random Forest, RBF SVM, and a compact Neural Network (`MLPClassifier`) under pooled 5-fold CV vs. cross-hospital leave-one-site-out (LOSO) shift across all 4 UCI cohorts (`cleveland`, `hungarian`, `switzerland`, `va`).
- **Custom Weighted Kernel + LLM Clinical Ratings (`src/kernel_svm.py`, `src/step7_llm.py`, `data/raw/llm_ratings.json`):** Scales preprocessed features by $\sqrt{w_f}$ inside an RBF SVM (preserving positive semidefiniteness), comparing `uniform`, `mi`, `rf`, `llm`, and `llm_soft` feature weights with paired stratified bootstrap 95% confidence intervals.
- **Calibration & Uncertainty-Based Selective Prediction (`src/abstention.py`, `src/step8_abstention.py`):** Evaluates probability calibration (`raw`, `sigmoid`, `isotonic`), Brier score, Expected Calibration Error (ECE), and coverage-vs-accuracy abstention across `confidence`, `disagreement`, `distance` (5-NN), and `random` signals for both `LogReg` and `WeightedSVM_LLM`.
- **Simulated Shift & Missingness (`src/step9_shift.py`):** Benchmarks all models across Gaussian measurement noise (`noise_0.5`, `noise_1.0`), random missingness (`missing_20`, `missing_40`), dropped diagnostic tests (`drop_ca_thal`), and demographic subgroup shifts (`male_only`, `female_only`).
- **External Validation (`src/step12_external.py`):** Tests UCI-trained models on the external Z-Alizadeh Sani CAD cohort (`data/external/z_alizadeh_sani.xlsx`).
- **RAG + FAISS Retrieval & Sensitivity (`src/rag.py`, `src/rag_demo.py`, `src/step11_rag_sensitivity.py`):** Indexes clinical documents in `data/docs/` using TF-IDF or SBERT embeddings with `faiss.IndexFlatIP` (falling back to NumPy if FAISS is unavailable), generates evidence-grounded explanations with abstention safety gates, and measures Hit@k / MRR across chunk sizes and overlaps.
- **ShiftGuard Clinical ML Workbench (`ui_server.py`, `api_fastapi.py`, `ui_backend.py`, `ui/`):** 12-section React 18 application covering Workspace, 5-group Patient Prediction, Explainability (Monte Carlo Shapley + LIME-style Ridge surrogate), Robustness Lab (LOSO + MCAR/MAR/MNAR + KS-test), Uncertainty Lab, Model Performance, Dataset Management & Audit, Model Management (`.joblib` persistence & 5-fold GridSearchCV tuning), Cardiac Investigations & Acute Symptom Safety, FAISS Research Assistant, SQLite Experiment History, and Settings.
- **Data Audit, Persistence & Safety (`src/audit.py`, `src/storage.py`, `src/cardiac_modules.py`):** Automated duplicate/IQR-outlier/leakage checks, SQLite persistence (`data/shiftguard.db`), and safety-isolated acute cardiac triage support.
- **Automated Test Suite (`tests/test_shiftguard.py`):** Covers dataset audit, leak-free preprocessing, missing/invalid inputs, persistence/tuning, uncertainty, KS shift, acute safety invariants, RAG abstention, and bootstrap contracts.
- **Lightweight Streamlit Prototype (`app.py`):** Alternative single-file Streamlit explorer.

---

## Setup & Usage

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

### Run Tests

```powershell
python -m unittest discover -s tests -v
```

### Launch ShiftGuard Web Application

```powershell
python ui_server.py
```
Then open `http://127.0.0.1:8000` in your browser.

*(Optional FastAPI backend if `fastapi` and `uvicorn` are installed: `uvicorn api_fastapi:app --host 127.0.0.1 --port 8000`)*

### Launch Lightweight Streamlit Dashboard

```powershell
python -m streamlit run app.py
```

### Run Experiments

```powershell
python src/evaluate.py
python src/step7_llm.py
python src/step8_abstention.py
python src/step9_shift.py
python src/step11_rag_sensitivity.py
python src/step12_external.py
python src/rag_demo.py
```
