# ShiftGuard Phase 4 — Final Verified Reliability & Explainability Summary

---

## 1. Refreshed End-to-End Comparison Across All Six Tasks

Metrics below reflect the freshly executed `python scripts\run_phase5_pipeline.py --mode quick` and `python scripts\run_phase6_pipeline.py --mode quick` runs after all Phase 4 code fixes:

| Task ID | Active Model | Calibrator | Test Brier (Uncal→Cal) | Test ECE+ (Uncal→Cal) | Error Unc AUROC | Combined Cov → Bal Acc (Risk) | Conformal Cov (Accepted Singleton%) | Combined OOD AUROC | SHAP Additivity Err |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `heart_disease_cleveland` | `random_forest` | **`platt_sigmoid`** | **`0.134→0.128`** | **`0.149→0.112`** | `0.7253` | `67.39% → 87.08%` (`0.129`) | `89.13%` (`100.0%`) | `1.000` | `0.0` |
| `heart_disease_multisite` | `logistic_regression` | `uncalibrated` | `0.124→0.124` | `0.098→0.098` | **`0.8718`** | `51.95% → 96.35%` (`0.038`) | `92.21%` (`100.0%`) | `1.000` | `0.0` |
| `heart_disease_harmonized_external` | `soft_voting_ensemble` | `isotonic` | `0.153→0.150` | `0.068→0.071` | `0.7374` | `63.16% → 88.53%` (`0.115`) | `95.39%` (`63.54%`) | `1.000` *(Int)* / `0.592` *(Tehran)* | `0.0` |
| `z_alizadeh_sani_cad` | `soft_voting_ensemble` | `platt_sigmoid` | `0.106→0.109` | `0.113→0.144` | **`0.8315`** | `73.91% → 85.00%` (`0.088`) | `91.30%` (`100.0%`) | `1.000` | `0.0` |
| `ecg_abnormality_ptbxl` | `xgboost` | `isotonic` | **`0.092→0.088`** | **`0.043→0.023`** | **`0.8420`** | `55.73% → 97.28%` (`0.029`) | `90.31%` (`100.0%`) | `0.997` | `1.3e-05` |
| `echo_post_mi_survival_baseline` | `decision_tree` | `temperature_scaling` | `0.221→0.244` | `0.301→0.371` | `0.3438` | `66.67% → 71.43%` (`0.500`) | *Deferred (`n_val=11`)* | `1.000` | `0.0` |

---

## 2. Summary of Code Changes Implemented in Phase 4

- **Calibration (`reliability_experiments/calibration.py`):** Regularized Platt (`C=10.0`), adaptive 5-fold OOF for cohorts `<600` rows, `len(y_val) >= 35` isotonic gating, and tiny-`n` Brier protection (improved Cleveland test Brier `0.1342 → 0.1278`, ECE `0.1486 → 0.1118`).
- **Uncertainty (`reliability_experiments/uncertainty.py`, `pipeline.py`, `inference.py`):** Zero-retraining native ensemble disagreement (`compute_native_ensemble_uncertainty`), confidence uncertainty, and `error_uncertainty_auroc` / `error_uncertainty_spearman`.
- **OOD (`reliability_experiments/ood.py`):** `is_ood_severe_mahalanobis` (`>1.5x` threshold), `combined_ood_score`, `false_negative_rate_ood`, `assess_ood_threshold_stability`, full IF + Combined gate reporting, and 12-feature multi-unit physiological range validation.
- **Conformal (`reliability_experiments/conformal.py`):** `accepted_mask` interaction metrics (`accepted_coverage`, `accepted_singleton_rate`, `abstained_ambiguous_two_class_rate`) and `class_coverage_gap`.
- **Abstention, API & PDF Safety (`inference.py`, `prediction_service.py`, `report_pdf.py`, `schema_builder.py`):** Complete withholding of `calibrated_probability`, `model_score`, `conformal_prediction_set`, and PDF score output whenever `prediction_status != "ACCEPTED"`; fixed `robustness_stress_tests` exposure in `/api/v1/models/{id}/performance`.
- **SHAP & Frontend Consistency (`shap_explainer.py`, `engine.py`, `text_formatter.py`, `reliability_explainer.py`, React UI):** Synced `LGBMClassifier`/`CatBoostClassifier` adapter metadata, exposed `additivity_max_abs_error` + pos/neg feature lists, enforced `activeSession.taskId === selectedTaskId` anti-staleness checks, unified missingness `%` calculations, and standardized plain-English reliability headings.

---

## 3. Executed Automated Verification Results (All Green)

| Suite | Command Executed | Verified Outcome |
| :--- | :--- | :--- |
| **Phase 5 Reliability Refresh** | `python scripts\run_phase5_pipeline.py --mode quick` | Completed across all 6 supported models + 2 blocked/deferred tasks; refreshed saved policies and reports. |
| **Phase 6 XAI Refresh** | `python scripts\run_phase6_pipeline.py --mode quick` | Completed across all 6 supported models; verified additivity error `<= 1.3e-05`. |
| **Python Backend, ML, Reliability & XAI Suite** | `python -m pytest tests\ -v` | **`57 passed, 0 failed`** (`82.16s`), including all 4 tests in `tests/test_phase4_reliability_xai.py` and `tests/test_phase8_pdf_and_reliability_sync.py`. |
| **Frontend TypeScript + Production Bundle** | `npm run build` (`tsc && vite build`) | **Passed** (`2,260` modules built into `dist/`, `13.77s`). |
| **Frontend UI & E2E Flow Suite** | `npm test` (`vitest run`) | **`2 test files passed (9 tests passed, 0 failed)`**. |
