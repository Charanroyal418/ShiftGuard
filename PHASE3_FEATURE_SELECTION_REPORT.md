# ShiftGuard Phase 3 — Feature Engineering & Feature Selection Report

All feature transformations and selectors in Phase 3 are encapsulated in picklable scikit-learn `Pipeline` / `ImbPipeline` transformers fitted strictly inside each training fold (`fit(X_train_fold, y_train_fold)`), guaranteeing zero data leakage across cross-validation, validation, or held-out test sets.

---

## 1. Engineered Clinical Interaction Features (`ClinicalInteractionTransform`)

Implemented in [`model_optimization/feature_transforms.py`](model_optimization/feature_transforms.py), domain-specific composite variables were constructed only from raw encoded columns present in each task:

1. **`heart_disease_cleveland` & `heart_disease_multisite`:**
   - `num__age * num__oldpeak` (ischemic ST depression weighted by age)
   - `cat__cp_4.0 * cat__exang_1.0` (asymptomatic chest pain co-occurring with exercise angina)
   - `cat__thal_7.0 * num__oldpeak` (reversible thallium perfusion defect × ST depression)
   - `num__ca * (1 + cat__cp_4.0)` (fluoroscopy vessel burden amplified in silent ischemia)
   - `cat__sex_1.0 * (-num__thalach)` (chronotropic reserve interaction)
   - `num__oldpeak / max(|num__thalach| + 2.0, 1.0)` (heart-rate-normalized ST depression)
   - `missingindicator` sum & high-missingness indicator (`miss_sum >= 2.0`) prior to missingness-indicator filtering on domain-shift tasks.
2. **`z_alizadeh_sani_cad`:**
   - `num__Typical Chest Pain * (1 + max(num__Region RWMA, 0))` (angina × echocardiographic wall motion abnormality)
   - `num__Age * num__Typical Chest Pain`
   - `num__Region RWMA - num__EF-TTE` (structural-functional left ventricular impairment contrast)
   - `num__Typical Chest Pain - 0.5 * (num__Atypical + num__Nonanginal)` (typical vs non-typical symptom contrast)
   - Composite ECG abnormality count (`Tinversion + St Depression + St Elevation + Q Wave`)
   - Composite metabolic risk burden (`DM + HTN + DLP`)
3. **`heart_disease_harmonized_external`:**
   - `num__age * cat__exertional_or_exercise_angina_1.0`, `num__age * cat__sex_1.0`, and `num__age * num__trestbps`.

---

## 2. Leakage-Free Preprocessing, Pruning & Selection Methods

| Component | Applied Tasks | Mechanism (Train-Fold Fit Only) | Purpose & Verified Impact |
| :--- | :--- | :--- | :--- |
| **`CollinearAndArtifactPruner`** | Cleveland, Multisite, Harmonized, Z-Alizadeh, PTB-XL | Removes constant columns, collinear columns with Pearson `|r| > 0.94` (`0.95` for PTB-XL MLP), and optionally `missingindicator` columns (`drop_missing_indicators=True` on Harmonized & Multisite). | Eliminates redundant multi-lead ECG measurements on PTB-XL and strips UCI-only missingness flags on Harmonized so models cannot memorize hospital site artifacts before external Tehran scoring. |
| **`TrainOnlyPercentileClipper`** | Standard tabular (`0.5%–99.5%`) & Echo (`2%–98%`) | Clamps continuous features using training split empirical quantiles. | Suppresses extreme laboratory/hemodynamic outliers (e.g., resting BP, cholesterol, echo LVDD/EPSS) without leaking test range. |
| **`SelectKBest(_mi_score_func)`** | `p3_rf_mi_selected` (`k=22` on Z-Alizadeh, `k=18` on UCI/Harmonized) | Mutual-information top-k selection with seeded deterministic estimator inside CV folds. | Reduced dimensionality for Random Forest; yielded `88.89%` validation accuracy on Cleveland (`selection_score=0.9045`). |
| **`SelectFromModel(L1 LogReg)`** | `p3_logreg_l1_selected` (`C=0.5`, `solver="liblinear"`) | Embedded L1 sparsity screening followed by tuned Logistic Regression. | Competitive on Cleveland (`CV AUC=0.9105`) and Z-Alizadeh (`CV AUC=0.9361`, Val Acc `91.11%`). |
| **`RFE(LogReg)` + `SMOTE`** | `p3_rf_smote_cv` (`k=min(16, n_feats//2)`) | Recursive feature elimination paired with `SMOTE(k_neighbors=3)` exclusively on training folds (`ImbPipeline`). | Tested class-balance oversampling cleanly without validation leakage; verified lower selection score than non-SMOTE linear/ensemble models across all 4 tabular tasks. |

---

## 3. Feature Dimensions & Top SHAP Predictive Drivers (Phase 6 Verified)

| Task ID | Raw Inputs | Encoded Features | Top 3 Verified Phase 6 Global SHAP Drivers |
| :--- | ---: | ---: | :--- |
| `heart_disease_cleveland` | 13 | 29 | `cat__thal_7.0`, `cat__cp_4.0`, `num__ca` |
| `heart_disease_multisite` | 13 | 41 | `cat__exang_1.0`, `missingindicator_num__ca`, `cat__cp_4.0` |
| `heart_disease_harmonized_external` | 5 | 11 | `cat__exertional_or_exercise_angina_1.0`, `cat__exertional_or_exercise_angina_0.0`, `num__age` *(top-3 via Phase 6 `p3_soft_voting_top3` KernelExplainer)* |
| `z_alizadeh_sani_cad` | 55 | 82 | `num__Typical Chest Pain`, `num__Region RWMA`, `num__Age` |
| `ecg_abnormality_ptbxl` | 279 | 279 | `ST_Amp_V2`, `T_Amp_V5`, `R_Amp_V3` |
| `echo_post_mi_survival_baseline` | 7 | 12 | `num__epss`, `num__wall_motion_index`, `num__fractional_shortening` |

**Critical Domain-Shift Observation (`heart_disease_multisite` vs `heart_disease_harmonized_external`):**  
- On `heart_disease_multisite` (internal pooled UCI sites only), `missingindicator_num__ca` is the #2 global SHAP driver (`41` encoded features), reflecting genuine site differences in angiography missingness across Cleveland/Hungarian/Switzerland/VA. Because external hospitals outside UCI do not share UCI recording workflows, [`CollinearAndArtifactPruner(..., drop_missing_indicators=True)`](model_optimization/feature_transforms.py) was applied inside Phase 3 candidates for `heart_disease_harmonized_external`, contributing to the `+0.0614` external Tehran ROC-AUC improvement (`0.6488 -> 0.7102`).
- In contrast, on `heart_disease_harmonized_external`, `cat__exertional_or_exercise_angina_1.0 / 0.0` remains the dominant predictor while Tehran records `Exertional CP = 0.0%` across all `303` patients—confirming that remaining generalization error at fixed probability thresholds stems from **clinical symptom coding divergence** rather than overfitting.
