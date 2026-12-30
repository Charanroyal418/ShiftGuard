# ShiftGuard Phase 3 — Final Authoritative Model Registry

This registry reflects the verified state of `saved_models/<task_id>/selected_model/` synchronized with [`reports/phase4/phase4_summary.json`](reports/phase4/phase4_summary.json) and active backend startup loading (`ShiftGuardRegistry`).

---

## 1. Active Selected Model Artifacts

| Task ID | Dataset Source | Selected Algorithm | Version Tag | Feature Count (Raw → Encoded) | Decision Threshold | Saved Model Bundle & Metadata Paths |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `heart_disease_cleveland` | UCI Heart Disease ID 45 (`n=303`) | `random_forest` | `phase4-quick-4fce4fa2` | `13 → 29` | `0.535993` | [model_bundle.joblib](saved_models/heart_disease_cleveland/selected_model/model_bundle.joblib)<br>[model_metadata.json](saved_models/heart_disease_cleveland/selected_model/model_metadata.json) |
| `heart_disease_multisite` | UCI Multi-Site CAD (`n=920`) | `logistic_regression` | `phase4-quick-a34112b1` | `13 → 41` | `0.550304` | [model_bundle.joblib](saved_models/heart_disease_multisite/selected_model/model_bundle.joblib)<br>[model_metadata.json](saved_models/heart_disease_multisite/selected_model/model_metadata.json) |
| `heart_disease_harmonized_external` | UCI Harmonized (`n=920`) + Tehran (`n=303`) | `soft_voting_ensemble` (`p3_soft_voting_top3`) | **`phase3-opt-161f995e`** | `5 → 11` | `0.410354` | [model_bundle.joblib](saved_models/heart_disease_harmonized_external/selected_model/model_bundle.joblib)<br>[model_metadata.json](saved_models/heart_disease_harmonized_external/selected_model/model_metadata.json) |
| `z_alizadeh_sani_cad` | Z-Alizadeh Sani Tehran (`n=303`) | `soft_voting_ensemble` (`opt_soft_voting_top3`) | `opt-v3-b552a4bf` | `55 → 82` | `0.413154` | [model_bundle.joblib](saved_models/z_alizadeh_sani_cad/selected_model/model_bundle.joblib)<br>[model_metadata.json](saved_models/z_alizadeh_sani_cad/selected_model/model_metadata.json) |
| `ecg_abnormality_ptbxl` | PTB-XL / PTB-XL+ ECG (`n=21,795`) | `xgboost` | `opt-v2-4b8ca42c` | `279 → 279` | `0.508806` | [model_bundle.joblib](saved_models/ecg_abnormality_ptbxl/selected_model/model_bundle.joblib)<br>[model_metadata.json](saved_models/ecg_abnormality_ptbxl/selected_model/model_metadata.json) |
| `echo_post_mi_survival_baseline` | UCI Echocardiogram (`n=74` labeled) | `decision_tree` *(Exploratory)* | `phase4-quick-75aab7a1` | `7 → 12` | `0.125000` | [model_bundle.joblib](saved_models/echo_post_mi_survival_baseline/selected_model/model_bundle.joblib)<br>[model_metadata.json](saved_models/echo_post_mi_survival_baseline/selected_model/model_metadata.json) |

---

## 2. Preserved Backups & Audit Artifacts

- **Frozen Pre-Phase-3 Snapshot:** [`reports/phase3_opt/phase3_baseline_snapshot.json`](reports/phase3_opt/phase3_baseline_snapshot.json) (captured `2026-12-30T15:43:15Z`)
- **Promoted Task Rollback Backups (`heart_disease_harmonized_external`):** Preserved under `saved_models/heart_disease_harmonized_external/phase3_pre_opt_backup/` and `saved_models/heart_disease_harmonized_external/previous_phase4_baseline/`.
- **Master Optimization & Domain-Shift Output:** [`reports/phase3_opt/phase3_results.json`](reports/phase3_opt/phase3_results.json)
- **Master Phase 4/5/6 Evaluation Reports (Synced):**
  - [`reports/phase4/phase4_summary.json`](reports/phase4/phase4_summary.json)
  - [`reports/phase5/phase5_reliability_report.md`](reports/phase5/phase5_reliability_report.md)
  - [`reports/phase6/phase6_xai_report.md`](reports/phase6/phase6_xai_report.md)
  - [`reports/optimization/cross_hospital_generalization.md`](reports/optimization/cross_hospital_generalization.md)

---

## 3. Verification Status & Gate for Phase 4

- **Python Test Suite (`python -m pytest tests\ -v`):** **`53 passed`** across Phase 1–8 foundations, dataset validation, model optimization, Phase 3 regression tests (`tests/test_phase3_model_optimisation.py`), AMI vs Panic research audit, FastAPI endpoints (`/predict`, `/reliability/evaluate`, `/explain`, `/schema`), and PDF export sync.
- **Frontend Test Suite (`npm test`):** **`2 test files passed (9 tests passed)`**.
- **Unsupported Clinical Differentiation Boundary:** Acute Myocardial Infarction vs. Panic Attack remains **literature-research-only** (`modeling_eligible: false`, insufficient paired emergency encounter classes in MIMIC-IV-ED Demo); no classifier bundle is registered for this task.
