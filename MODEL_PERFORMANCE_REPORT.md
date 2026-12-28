# ShiftGuard — Model Performance & Generalization Report

> **Strict Reporting Standard:** All metrics below reflect verified values directly recorded in `reports/optimization/baseline_snapshot.json`, `reports/phase4/*_summary.json`, `saved_models/*/selected_model/model_metadata.json`, and `reports/optimization/cross_hospital_generalization.md`. Raw un-abstained accuracy is kept strictly separate from Phase 5 selective accuracy with coverage.

---

## 1. Baseline vs. Latest Saved Models on Disk

| Task ID | Original Phase 4 Model (`Acc`) | Active Model on Disk (`selected_model`) | Raw Test Acc | Default `0.50` Acc | Balanced Acc | Sensitivity | Specificity | ROC-AUC | Test N |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `z_alizadeh_sani_cad` | `logistic_regression` (89.13%) | `opt_soft_voting_top3` (`opt-v3`) | **89.13%** | 84.78% | 83.10% | 96.97% | 69.23% | 0.9068 | 46 |
| `heart_disease_cleveland` | `random_forest` (86.96%) | `random_forest` (`phase4-quick`, restored via val) | **86.96%** | 84.78% | 86.48% | 80.95% | **92.00%** | 0.9067 | 46 |
| `ecg_abnormality_ptbxl` | `xgboost` (84.49%) | `ptbxl_xgboost_deep_reg` (`opt-v2`, 279 feat) | **86.94%** | **87.12%** | 87.69% | 81.62% | 93.77% | **0.9500** | 2,198 |
| `heart_disease_harmonized_external` | `gradient_boosting` (79.61% int / 55.12% ext) | `gradient_boosting` (`phase4-quick`, restored via val) | **79.61%** int / **55.12%** ext | 78.95% int | 79.66% / 61.65% | 75.32% / 46.30% | 84.00% / 77.01% | 0.8616 / 0.6488 | 152 / 303 |
| `heart_disease_multisite` | `logistic_regression` (78.57%) | `logistic_regression` (`phase4-quick`, restored via val) | **78.57%** | **79.22%** | 78.97% | 75.58% | 82.35% | 0.9095 | 154 |
| `echo_post_mi_survival_baseline` | `decision_tree` (66.67%) | `decision_tree` (`phase4-quick`) | **66.67%** | **83.33%** | 75.00% | 100.00% | 50.00% | 0.7813 | 12 |

### Notable Optimization Outcomes & Honest Regressions
1. **PTB-XL (`84.49% -> 86.94%` / `87.12%` default; ROC-AUC `0.9268 -> 0.9500`):** Expanding Uni-G extraction from 160 to 279 patient-disjoint lead/axis/criteria features plus regularized deep XGBoost raised test sensitivity `+5.10 pp` (`76.52% -> 81.62%`) and PR-AUC (`0.9522 -> 0.9659`).
   - *Pending Experiment:* Iteration-3 `ecg_abnormality_ptbxl` re-run (`LightGBM`, `CatBoost`, `Weighted Voting`) and `run_ptbxl_waveforms_only.py` (`100 Hz` 12-lead `SE-ResNet1D` + multimodal fusion) have been implemented in `model_optimization/` but halted mid-run due to low available RAM (`0.81 GB` free of `8.27 GB` total).
2. **Multisite Restoration (`logistic_regression` restored via `Val AUC 0.8894 > 0.8829`):** Although an intermediate Iteration-3 tuned run temporarily traded sensitivity/threshold calibration (`67.65% -> 79.41%` specificity), validation ROC-AUC model selection restored the stronger `logistic_regression` baseline (**78.57%** selected / **79.22%** @ `0.50`, ROC-AUC **0.9095**, specificity **82.35%**).
3. **Harmonized External Restoration (`gradient_boosting` restored via `Val AUC 0.8339 > 0.8279`):** `opt_stacking_top3` reached `80.92%` on internal test splits (`0.8717` AUC), but the validation-selected `gradient_boosting` baseline had higher validation ROC-AUC (`0.8339`) and was restored (`79.61%` internal / `55.12%` Tehran, ROC-AUC `0.8616` / `0.6488`).
4. **Cleveland Restoration (`random_forest` restored via `Val AUC 0.9623 > 0.9544`):** `opt_stacking_top3` had previously regressed Cleveland (`86.96% -> 76.09%`) on `n_test = 46`. Running `restore_stronger_baselines.py` restored the stronger **86.96%** `random_forest` (`0.9067` test ROC-AUC, `92.00%` specificity) to `selected_model/`.
5. **Echo Post-MI Survival (`n_test = 12`):** `95%` bootstrap accuracy CI is `[41.67%, 91.67%]`; insufficient sample size precludes complex ensemble claims.

---

## 2. Cross-Hospital External Generalization (UCI -> Tehran Z-Alizadeh Sani)

Verified results from `reports/optimization/cross_hospital_generalization.md`:

### A. Feature Definition Mismatch Root Cause
- **Tehran `Exertional CP` is `0.0%` positive across all 303 patients**, whereas UCI stress-induced angina (`exang`) is `37.9%` positive.
- **CAD prevalence shift:** UCI pooled `55.33%` (`n=920`) vs. Tehran `71.29%` (`n=303`).

### B. Zero-Shot & Unsupervised Domain Adaptation (ZERO Tehran Labels Used)

| Track | Internal Acc | Internal AUC | Tehran Acc | Tehran Bal Acc | Tehran ROC-AUC | Clamped Saerens Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `track_a1_5feat_zero_shot_logreg` | 67.39% | 0.7627 | 50.50% | 62.53% | 0.7080 | 30.36% |
| `track_a2_5feat_unsupervised_coral` | 68.84% | 0.7627 | **62.05%** | 64.80% | 0.7288 | 60.73% |
| `track_b1_expanded_shared_no_exang_zero_shot` | 78.99% | 0.8162 | 62.38% | **69.15%** | **0.7826** | 35.64% |
| `track_b2_expanded_shared_unsupervised_coral` | 77.54% | 0.8264 | 36.30% | 51.89% | 0.7781 | 33.99% |
| `track_b3_expanded_continuous_only_coral` | **79.71%** | 0.8185 | 60.73% | 68.33% | 0.7790 | 33.99% |
| `track_b4_expanded_domain_importance_weighted` | 78.26% | 0.8158 | **63.70%** | 69.05% | 0.7518 | 37.29% |

### C. Target-Labelled Calibration Reference (Explicitly Requires 30% Tehran Labels)
- Platt logistic recalibration (`n=90` labeled Tehran -> `n=213` holdout): **79.34%** accuracy (`0.7854` ROC-AUC).
- Local target-domain shared-schema model (`n=90` -> `n=213`): **81.69%** accuracy (**0.8873** ROC-AUC).

---

## 3. Leave-One-Hospital-Out (LOSO) Within UCI (4 Sites)

Verified from `reports/optimization/cross_hospital_generalization.md`:

| Held-Out Hospital | Train N | Test N | Positive Rate | Accuracy | Balanced Acc | Sensitivity | Specificity | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cleveland` | 617 | 303 | 45.9% | 77.56% | 77.79% | 80.58% | 75.00% | 0.8624 |
| `hungarian` | 626 | 294 | 36.0% | **78.23%** | **79.48%** | 83.96% | 75.00% | **0.8762** |
| `switzerland` | 797 | 123 | 93.5% | 70.73% | 66.90% | 71.30% | 62.50% | 0.7054 |
| `va_long_beach` | 720 | 200 | 74.5% | 73.00% | 61.89% | 84.56% | 39.22% | 0.7402 |
