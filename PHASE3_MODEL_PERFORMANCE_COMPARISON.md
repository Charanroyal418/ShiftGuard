# ShiftGuard Phase 3 — Before vs. After Model Performance & Generalisation Comparison

All metrics below are directly read from [`reports/phase3_opt/phase3_baseline_snapshot.json`](reports/phase3_opt/phase3_baseline_snapshot.json), [`reports/phase4/phase4_summary.json`](reports/phase4/phase4_summary.json), [`reports/optimization/cross_hospital_generalization.md`](reports/optimization/cross_hospital_generalization.md), and [`reports/phase5/phase5_reliability_report.md`](reports/phase5/phase5_reliability_report.md).

---

## 1. Before vs. After Held-Out Test Performance (All Six Tasks)

| Task | Model Status (Baseline → Phase 3) | Split (Tr/Va/Te) | Test Acc (Sel Thr) | Test Acc (@0.50) | Bal Acc | Sensitivity | Specificity | F1 | ROC-AUC [95% CI] | PR-AUC | MCC |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cleveland CAD** | `random_forest` (`phase4-quick-4fce4fa2`)<br>*Baseline Preserved* | 212 / 45 / 46 | **86.96%** | 84.78% | 86.48% | 80.95% | 92.00% | 0.8500 | **0.9067**<br>`[0.8129, 0.9807]` | 0.9081 | 0.7380 |
| **Multisite CAD** | `logistic_regression` (`phase4-quick-a34112b1`)<br>*Baseline Preserved* | 613 / 153 / 154 | **78.57%** | 79.22% | 78.97% | 75.58% | 82.35% | 0.7975 | **0.9095**<br>`[0.8658, 0.9535]` | 0.9282 | 0.5754 |
| **Harmonized (Before)** | `gradient_boosting` (`phase4-quick-161f995e`)<br>*Replaced Baseline* | 612 / 156 / 152 | 79.61% | — | 79.66% | 75.32% | 84.00% | 0.7891 | 0.8616 | 0.8412 | 0.5951 |
| **Harmonized (After)** | `soft_voting_ensemble` (`phase3-opt-161f995e`)<br>**Promoted in Phase 3** | 612 / 156 / 152 | 78.29% | **78.95%** | 78.28% (Sel)<br>**79.01%** (@0.5) | **79.22%** | 77.33% | 0.7871 | **0.8639**<br>`[0.7966, 0.9169]` | **0.8423** | 0.5657 |
| **Z-Alizadeh Sani CAD** | `soft_voting_ensemble` (`opt-v3-b552a4bf`)<br>*Baseline Preserved* | 212 / 45 / 46 | **89.13%** | 84.78% | 83.10% | 96.97% | 69.23% | 0.9275 | **0.9068**<br>`[0.7924, 0.9735]` | 0.9613 | 0.7227 |
| **PTB-XL ECG** | `xgboost` (`opt-v2-4b8ca42c`)<br>*Baseline Preserved* | 17,414 / 2,183 / 2,198 | **86.94%** | **87.12%** | 87.69% | 81.62% | 93.77% | 0.8754 | **0.9500**<br>`[0.9417, 0.9587]` | 0.9659 | 0.7484 |
| **Echo Survival** | `decision_tree` (`phase4-quick-75aab7a1`)<br>*Baseline Preserved (Exploratory)* | 51 / 11 / 12 | **66.67%** | **83.33%** | 75.00% | 100.00% | 50.00% | 0.6667 | **0.7813**<br>`[0.4444, 1.0000]` | 0.5500 | 0.5000 |

---

## 2. Confusion Matrices on Held-Out Test Sets (Selected Thresholds)

| Task | TN | FP | FN | TP | Threshold (`selected_threshold`) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `heart_disease_cleveland` | 23 | 2 | 4 | 17 | `0.535993` | High specificity (`92.00%`), low FP rate on `n=46`. |
| `heart_disease_multisite` | 56 | 12 | 21 | 65 | `0.550304` | Stronger F1 (`0.8095`) and accuracy (`79.22%`) at `0.50`. |
| `heart_disease_harmonized_external` (Internal) | 58 | 17 | 16 | 61 | `0.410354` | Baseline before: TN=63, FP=12, FN=19, TP=58 (`thr=0.513887`). Phase 3 reduced FN (`19->16`). |
| `heart_disease_harmonized_external` (Tehran `n=303`) | 69 | 18 | 125 | 91 | `0.410354` | Baseline before: TN=67, FP=20, FN=116, TP=100. ROC-AUC rose `+0.0614`. |
| `z_alizadeh_sani_cad` | 9 | 4 | 1 | 32 | `0.413154` | Only 1 missed CAD case (`Sensitivity 96.97%`). |
| `ecg_abnormality_ptbxl` | 903 | 60 | 227 | 1008 | `0.508806` | Patient-disjoint holdout (`n=2,198`). |
| `echo_post_mi_survival_baseline` | 4 | 4 | 0 | 4 | `0.125000` | At `0.50`: TN=6, FP=2, FN=0, TP=4 (`83.33%` Acc). `n=12` is too small for sharp inference. |

---

## 3. External Generalization & Domain Shift Results (Zero Target Labels vs. Target Recalibration)

### A. UCI → Tehran (`n=303`, CAD prevalence `71.29%` vs UCI `55.33%`)

| Model / Domain Adaptation Track | Target Labels Used | Internal ROC-AUC | External Tehran Acc | Tehran Bal Acc | Tehran ROC-AUC | Tehran PR-AUC | Tehran Sensitivity | Tehran Specificity |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `gradient_boosting` | None (zero-shot) | 0.8616 | 55.12% | 61.65% | 0.6488 | 0.8092 | 46.30% | 77.01% |
| **Phase 3 `p3_soft_voting_top3` (Selected)** | **None (zero-shot)** | **0.8639** | 52.81% | 60.72% | **0.7102** | **0.8559** | 42.13% | **79.31%** |
| Unsupervised Saerens EM on `p3_soft_voting_top3` | None (`π_est=0.0001`) | — | 28.71% | 50.00% | 0.7102 | 0.8559 | 0.00% | 100.00% |
| `track_a2_5feat_unsupervised_coral` | None | 0.7627 | 62.05% | 64.80% | 0.7288 | — | — | — |
| `track_b1_expanded_shared_no_exang_zero_shot` | None | 0.8162 | 62.38% | **69.15%** | **0.7826** | — | — | — |
| `track_b4_expanded_domain_importance_weighted` | None | 0.8158 | **63.70%** | 69.05% | 0.7518 | — | 56.48% | 81.61% |
| Platt Recalibration (`30%` Tehran `n=90 -> n=213`) | **Requires target labels** | — | **79.34%** | 71.30% | 0.7854 | — | — | — |
| Target Retrained Shared Schema (`n=90 -> n=213`) | **Requires target labels** | — | **81.69%** | **79.81%** | **0.8873** | — | — | — |

### B. Leave-One-Hospital-Out (LOSO) Across UCI Cohort (`n=920`)

| Held-Out Site | Train N | Test N | Test CAD Prevalence | Accuracy | Balanced Acc | Sensitivity | Specificity | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cleveland` | 617 | 303 | 45.87% | 77.56% | 77.79% | 80.58% | 75.00% | **0.8624** |
| `hungarian` | 626 | 294 | 36.05% | **78.23%** | **79.48%** | 83.96% | 75.00% | **0.8762** |
| `switzerland` | 797 | 123 | 93.50% | 70.73% | 66.90% | 71.30% | 62.50% | 0.7054 |
| `va_long_beach` | 720 | 200 | 74.50% | 73.00% | 61.89% | **84.56%** | 39.22% | 0.7402 |

---

## 4. Phase 5 Reliability Summary After Phase 3 Update

From [`reports/phase5/phase5_reliability_report.md`](reports/phase5/phase5_reliability_report.md):

| Task | Calibrator Selected | Brier (Uncal → Cal) | ECE (Uncal → Cal) | Selective Coverage | Selective Acc / Bal Acc | OOD AUROC | Conformal 90% Cov |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `heart_disease_cleveland` | `isotonic` | `0.1048 → 0.1074` | `0.077 → 0.087` | 71.74% | 90.91% / 90.69% | 0.562 | 86.96% |
| `heart_disease_multisite` | `temperature_scaling` | `0.1301 → 0.1235` | `0.107 → 0.087` | 67.53% | 86.54% / 86.54% | 0.558 | 87.66% |
| `heart_disease_harmonized_external` | `temperature_scaling` | `0.1538 → 0.1506` | `0.073 → 0.068` | 63.16% | 88.54% / **88.53%** | **0.875** | 92.11% |
| `z_alizadeh_sani_cad` | `platt_sigmoid` | `0.0853 → 0.0954` | `0.113 → 0.144` | 71.74% | **96.97%** / **93.33%** | 0.541 | 89.13% |
| `ecg_abnormality_ptbxl` | `isotonic` | `0.0870 → 0.0858` | `0.025 → 0.017` | 69.75% | **93.10%** / **92.84%** | 0.554 | 89.81% |
| `echo_post_mi_survival_baseline` | `temperature_scaling` | `0.2194 → 0.1816` | `0.305 → 0.264` | 66.67% | 75.00% / 75.00% | 0.583 | 83.33% |

*(Note: Small-validation calibration guard evaluated Brier gain `>= 0.005` and ECE stability on `validation` splits; on tiny `n_test` splits (`n=46` / `n=12`), test-set Brier/ECE still reflects discrete finite-sample variance.)*
