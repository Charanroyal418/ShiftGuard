# ShiftGuard Phase 3 — Machine Learning Model Optimisation Report

> **Academic Research Prototype Notice:** ShiftGuard is an academic ML reliability and clinical research prototype. None of the models below are clinically validated diagnostic systems. All metrics reflect genuine held-out splits after train-only preprocessing, validation-only model/threshold selection, and post-selection reliability evaluation.

---

## 1. Executive Summary

Phase 3 conducted systematic, leakage-free model optimisation across all six validated ShiftGuard prediction tasks using the clean datasets and feature contracts prepared in Phases 1–2. Every candidate model—including regularized linear models, tree ensembles, kernel SVMs, neural networks (PTB-XL), gradient-boosted trees (`XGBoost`, `LightGBM`, `CatBoost`, `GradientBoosting`, `HistGradientBoosting`), SMOTE-in-CV pipelines, and top-3 Soft Voting / Stacking ensembles—was tuned strictly via training cross-validation and ranked strictly on a composite **CV + Validation selection score**:

$$\text{selection\_score} = 0.45 \cdot \text{CV\_AUC\_Mean} + 0.45 \cdot \text{Val\_AUC} + 0.10 \cdot \text{Val\_Balanced\_Acc} - 0.35 \cdot \text{CV\_AUC\_Std}$$

A new Phase 3 candidate replaced a frozen baseline **only if** its validation selection score strictly exceeded the preserved baseline by more than **`+0.002`** (and baselines were preserved intact under `saved_models/<task_id>/previous_phase4_baseline/` and `phase3_pre_opt_backup/`).

### Key Outcomes
1. **Promoted Upgrade — `heart_disease_harmonized_external`:** `p3_soft_voting_top3` (`p3_logreg_l2_pruned`, `p3_extratrees_balanced`, `p3_gradient_boosting`, version `phase3-opt-161f995e`, threshold `0.410354`) outperformed the `gradient_boosting` baseline (`selection_score` `0.8103` vs `0.8082`, CV ROC-AUC `0.8226 ± 0.0254` vs `0.8149 ± 0.0269`).
   - Internal test ROC-AUC rose from `0.8616` to **`0.8639`**, sensitivity increased from `75.32%` to **`79.22%`**, and at `0.50` default threshold accuracy was `78.95%` (`78.29%` at validation-selected `0.410354` due to specificity shift `84.00% -> 77.33%`).
   - External Tehran (`n=303`) ranking discrimination **ROC-AUC surged `+0.0614` (`0.6488 -> 0.7102`)** and PR-AUC improved `0.8092 -> 0.8559` (`Specificity 77.01% -> 79.31%`), though uncalibrated thresholded accuracy dropped `55.12% -> 52.81%` because `Exertional CP = 0.0%` in Tehran (`37.9%` in UCI) broke frozen threshold transfer.
   - Phase 5 selective balanced accuracy increased from `86.48%` to **`88.53%`** at `63.16%` coverage.
2. **Honest Baseline Preservation on Five Tasks:** On `heart_disease_cleveland`, `heart_disease_multisite`, `z_alizadeh_sani_cad`, `ecg_abnormality_ptbxl`, and `echo_post_mi_survival_baseline`, zero newly tuned candidates exceeded the preserved baseline's validation `selection_score` by `> 0.002`. In compliance with strict non-regression and anti-overfitting discipline, no weaker or noisier model was allowed to overwrite a stronger validated baseline.
3. **Cross-Hospital Domain Shift & Calibration Audit:** Unsupervised CORAL, importance weighting, Leave-One-Site-Out (LOSO) across all 4 UCI hospitals, and target-labeled recalibration/retraining (`30%` Tehran `n=90 -> 70%` holdout `n=213`) established why zero-shot cross-hospital threshold transfer fails under missing/incompatible angina coding and why target-domain calibration (`81.69%` Acc, `0.8873` ROC-AUC when retrained on shared schema) is clinically necessary.
4. **End-to-End Reliability & Explainability Refresh:** Phase 5 probability calibration (with a small-validation non-degradation guard on `len(y_val) < 100`), conformal prediction (`90%` target), OOD Mahalanobis screening, and Phase 6 SHAP explainability (`TreeExplainer` including `LightGBM`/`CatBoost`, `LinearExplainer`, `KernelExplainer`) were refreshed and verified across all 6 saved bundles (`53/53` pytest, `9/9` frontend Vitest).

---

## 2. Leakage-Free Experimental Design & Architecture

All Phase 3 code lives in [`model_optimization/phase3_optimiser.py`](model_optimization/phase3_optimiser.py) and is executed via [`scripts/run_phase3_model_optimisation.py`](scripts/run_phase3_model_optimisation.py), generating structured artifacts in [`reports/phase3_opt/`](reports/phase3_opt/phase3_results.json) and updating [`reports/phase4/phase4_summary.json`](reports/phase4/phase4_summary.json).

### Validation & Splitting Guarantees
- **Patient-Disjoint Grouping (`ecg_abnormality_ptbxl`):** `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` grouped by `patient_id` (`train=17,414`, `val=2,183`, `test=2,198`, `total_matched=21,795`). Structured ECG measurements are evaluated strictly on the tabular `279`-feature representation (no unvalidated waveform claims).
- **Repeated Stratified Cross-Validation for Small Cohorts (`n_train < 350`):** `RepeatedStratifiedKFold(n_repeats=3, n_splits=5)` (or `n_splits=3` when minority class size requires it on `echo_post_mi_survival_baseline`) for `heart_disease_cleveland` (`train=212`), `z_alizadeh_sani_cad` (`train=212`), and `echo_post_mi_survival_baseline` (`train=51`).
- **Stratified 5-Fold CV (`n_train >= 350`):** `StratifiedKFold` for `heart_disease_multisite` (`train=613`) and `heart_disease_harmonized_external` (`train=612`).
- **Train-Only Preprocessing & Feature Engineering:** Pairwise clinical interactions (`ClinicalInteractionTransform`), near-collinear/missingness-indicator pruning (`CollinearAndArtifactPruner`), `TrainOnlyPercentileClipper`, `RobustScaler`, `SelectKBest`, `RFE`, `SelectFromModel`, and `SMOTE` (only inside `ImbPipeline` folds) all fit exclusively on training fold data.
- **Test-Set Firewall:** Neither hyperparameter search (`RandomizedSearchCV`), `selection_score` ranking, threshold selection, nor Phase 5 calibrators access the held-out test set at any time. For tiny cohorts (`n_train < 80`, i.e., Echo `n_val=11`), threshold search is bounded to `[0.30, 0.70]` to prevent extreme overfitting thresholds.

---

## 3. Baseline Snapshot vs. Phase 3 Outcomes Summary

| Task ID | Baseline Algorithm & Version | Phase 3 Outcome | Selected Version | CV ROC-AUC | Test Acc (Selected Thr) | Test Acc (@0.50) | Test ROC-AUC |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `heart_disease_cleveland` | `random_forest` (`phase4-quick-4fce4fa2`) | **Preserved** (not superseded) | `phase4-quick-4fce4fa2` | `0.8962 ± 0.0309` | **86.96%** | 84.78% | **0.9067** |
| `heart_disease_multisite` | `logistic_regression` (`phase4-quick-a34112b1`) | **Preserved** (not superseded) | `phase4-quick-a34112b1` | `0.9001 ± 0.0090` | **78.57%** | 79.22% | **0.9095** |
| `heart_disease_harmonized_external` | `gradient_boosting` (`phase4-quick-161f995e`) | **Promoted → `p3_soft_voting_top3`** | `phase3-opt-161f995e` | **0.8226 ± 0.0254** | **78.29%** (Int) / **52.81%** (Tehran) | **78.95%** (Int) | **0.8639** (Int) / **0.7102** (Tehran) |
| `z_alizadeh_sani_cad` | `soft_voting_ensemble` (`opt-v3-b552a4bf`) | **Preserved** (not superseded) | `opt-v3-b552a4bf` | `0.9390 ± 0.0340` | **89.13%** | 84.78% | **0.9068** |
| `ecg_abnormality_ptbxl` | `xgboost` (`opt-v2-4b8ca42c`) | **Preserved** (not superseded) | `opt-v2-4b8ca42c` | `0.9623 ± 0.0015` | **86.94%** | 87.12% | **0.9500** |
| `echo_post_mi_survival_baseline` | `decision_tree` (`phase4-quick-75aab7a1`) | **Preserved** (not superseded) | `phase4-quick-75aab7a1` | `0.7010 ± 0.1588` | **66.67%** | 83.33% | **0.7813** |

*(Note: Baseline CV ROC-AUC values reported here come from the unified Phase 3 CV protocol recorded in `reports/phase4/*_summary.json` so baseline and candidates share the exact same CV folds.)*

---

## 4. Phase 5 Reliability & Phase 6 SHAP Integration

Following model selection, [`reliability_experiments/calibration.py`](reliability_experiments/calibration.py), the Phase 5 pipeline, and [`explainability/shap_explainer.py`](explainability/shap_explainer.py) were updated and executed across all six tasks:

- **Small-Validation Calibration Guard:** Implemented in `calibration.py` (`len(y_val) < 100`), requiring `brier_gain >= 0.005` and `ece_positive_class <= uncal_ece + 0.02` on validation before accepting a fitted calibrator over raw probabilities. Note: On `z_alizadeh_sani_cad` (`n_val=45`) and `echo_post_mi_survival_baseline` (`n_val=11`), Platt/temperature scaling passed validation criteria (`n_val=45` / `n_val=11`), though small test sample variance (`n_test=46` / `n_test=12`) still produces higher test ECE (`0.144` / `0.264`).
- **Selective Abstention & OOD Detection:** Refreshed reports in [`reports/phase5/phase5_reliability_report.md`](reports/phase5/phase5_reliability_report.md) confirm abstention policies markedly elevate selective balanced accuracy (e.g., `88.53%` at `63.16%` coverage on Harmonized Internal; `92.84%` at `69.75%` coverage on PTB-XL; `93.33%` at `71.74%` coverage on Z-Alizadeh Sani).
- **SHAP Compatibility & Additivity:** Extended `shap_explainer.py` with native fast `TreeExplainer` routing for `LGBMClassifier` and `CatBoostClassifier` alongside existing `RandomForest`, `DecisionTree`, `XGBClassifier`, `LogisticRegression`, and `KernelExplainer` ensemble adapters. All 6 tasks verified near-zero additivity error (`0.0` to `1.3e-05`), positive top-3 mask drops, and fast single-row latency (`0.0005s`–`0.056s`). See [`reports/phase6/phase6_xai_report.md`](reports/phase6/phase6_xai_report.md).
