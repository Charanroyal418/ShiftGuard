# ShiftGuard — Phase 1 Complete ML Model & Optimization Audit

> **Source of Truth:** Every metric below is verified directly from `saved_models/*/selected_model/model_metadata.json`, `saved_models/*/reliability/reliability_policy.json`, `reports/phase4/phase4_summary.json`, `reports/phase5/phase5_reliability_report.md`, `reports/phase6/phase6_xai_report.md`, `reports/optimization/data_quality_and_baseline_audit.md`, and `reports/optimization/cross_hospital_generalization.md`.

---

## 1. Master Performance Table — All 6 Saved Models

| Task ID | Active Model & Version | Splits (`Tr / Val / Te`) | Raw / Tran Feat | CV AUC | Test Acc (Selected Thr) | Test Acc (`0.50`) | Bal Acc | Sens | Spec | F1 | Test ROC-AUC | Sel Bal Acc @ Cov |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `z_alizadeh_sani_cad` | `soft_voting_ensemble` (`opt-v3-b552a4bf`) | `212 / 45 / 46` | `55 / 82` | 0.9338 | **89.13%** | 84.78% | 83.10% | 96.97% | 69.23% | 0.9275 | 0.9068 | 85.78% @ 89.1% |
| `heart_disease_cleveland` | `random_forest` (`phase4-quick-4fce4fa2`) | `212 / 45 / 46` | `13 / 29` | 0.8989 | **86.96%** | 84.78% | 86.48% | 80.95% | **92.00%** | 0.8500 | 0.9067 | 89.29% @ 60.9% |
| `ecg_abnormality_ptbxl` | `xgboost` (`opt-v2-4b8ca42c`) | `17,414 / 2,183 / 2,198` | `150 / 279` | **0.9623** | **86.94%** | **87.12%** | **87.69%** | 81.62% | **93.77%** | 0.8754 | **0.9500** | **97.29%** @ 56.0% |
| `heart_disease_harmonized_external` | `gradient_boosting` (`phase4-quick-161f995e`) | `612 / 156 / 152` (+303 ext) | `5 / 11` | 0.8093 | **79.61%** int / **55.12%** ext | 78.95% int | 79.66% / 61.65% | 75.32% / 46.30% | 84.00% / 77.01% | 0.7891 / 0.5952 | 0.8616 / 0.6488 | 86.48% @ 67.8% |
| `heart_disease_multisite` | `logistic_regression` (`phase4-quick-a34112b1`) | `613 / 153 / 154` | `13 / 41` | 0.8934 | **78.57%** | **79.22%** | 78.97% | 75.58% | 82.35% | 0.7975 | 0.9095 | 96.35% @ 52.0% |
| `echo_post_mi_survival_baseline` | `decision_tree` (`phase4-quick-75aab7a1`) | `51 / 11 / 12` | `7 / 12` | 0.7273 | **66.67%** | **83.33%** | 75.00% | 100.0% | 50.00% | 0.6667 | 0.7813 | 71.43% @ 66.7% |

---

## 2. Detailed Model-by-Model Audit

### 1. Random Forest — `heart_disease_cleveland`
- **Dataset & Splits:** UCI Cleveland (`n=303`), duplicate-grouped stratified `212 / 45 / 46`; target `num > 0` (`45.87%` positive total; Test `21` pos / `25` neg).
- **Features & Preprocessing:** `13` raw -> `29` transformed (`UCITabularFeatureEngineer` adds 3 ratios/proxies + train-only median imputation/indicator + `StandardScaler` + `OneHotEncoder`). Zero feature selection applied (`8` collinear pairs present).
- **Hyperparameters:** `RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=5, random_state=42)`; threshold `0.535993` selected on val (`bal_acc=0.9286`).
- **Metrics:** Val Acc `93.33%` (AUC `0.9623`); Test @ `0.536`: Acc `86.96%` (CI `[78.26%, 95.65%]`), Prec `89.47%`, Sens `80.95%`, Spec `92.00%`, F1 `0.8500`, ROC-AUC `0.9067`, PR-AUC `0.9081`, CM `{tn:23, fp:2, fn:4, tp:17}`. Calibration: `isotonic` improved Brier `0.1342 -> 0.1320` & ECE `0.1486 -> 0.1128`.
- **Root Causes of Limited Performance & Overfitting:** Very small validation/test sets (`n=45`/`46`; each patient = `2.17 pp` swing), noticeable Val-to-Test AUC drop (`0.9623 -> 0.9067`), and referral-cohort ceiling. Adding unpruned interaction terms + stacking (`opt_stacking_top3`) previously collapsed test accuracy from `86.96%` to `76.09%` before restoration.

### 2. Logistic Regression — `heart_disease_multisite`
- **Dataset & Splits:** Pooled UCI 4 hospitals (`n=920`: Cleveland `303`, Hungarian `294`, VA Long Beach `200`, Switzerland `123`), `613 / 153 / 154` (`55.33%` positive; Test `86` pos / `68` neg).
- **Features & Preprocessing:** `13` raw -> `41` transformed (includes `8` `missingindicator_*` features); no feature selection (`25` high-correlation pairs).
- **Hyperparameters:** `LogisticRegression(C=0.1, max_iter=2000)`, threshold `0.550304`.
- **Metrics:** Val Acc `81.05%` (AUC `0.8894`); Test @ `0.550`: Acc `78.57%` (`79.22%` @ `0.50`), Prec `84.42%`, Sens `75.58%`, Spec `82.35%`, F1 `0.7975`, ROC-AUC `0.9095`, CM `{tn:56, fp:12, fn:21, tp:65}`. Calibration: `uncalibrated` retained (`Brier=0.1236`, `ECE=0.0982`).
- **Root Causes of Limited Performance & Domain Shift:** Site-correlated missingness (`Switzerland` lacks cholesterol; `Hungary`/`VA` lack `ca`/`thal`). Phase 6 SHAP ranks `num__missingindicator_chol` (#2) and `num__missingindicator_ca` (#3) among top drivers—the model exploits missingness artifacts rather than pure physiology. In 4-site LOSO (`cross_hospital_generalization.md`), accuracy/AUC drops on `va_long_beach` (`73.00%`, Spec `39.22%`, AUC `0.7402`) and `switzerland` (`70.73%`, Bal Acc `66.90%`, AUC `0.7054`). Also `threshold=0.5503` reduces test sensitivity (`79.07% -> 75.58%`) vs `0.50`.

### 3. Gradient Boosting — `heart_disease_harmonized_external`
- **Dataset & Splits:** UCI 4 sites (`612 / 156 / 152`; internal Test `77` pos / `75` neg) -> External Tehran Z-Alizadeh Sani (`n=303`; `216` pos / `87` neg, `71.29%` prevalence).
- **Features & Preprocessing:** Restricted to `5` harmonized variables (`age, trestbps, sex, fbs_gt_120, exertional_or_exercise_angina`) -> `11` encoded features; external Tehran transformed without refitting.
- **Hyperparameters:** `GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05)`, threshold `0.513887`.
- **Metrics:** Internal Test: Acc `79.61%`, Prec `82.86%`, Sens `75.32%`, Spec `84.00%`, F1 `0.7891`, ROC-AUC `0.8616`, CM `{tn:63, fp:12, fn:19, tp:58}`. **External Tehran (`n=303`):** Acc **`55.12%`**, Bal Acc **`61.65%`**, Sens **`46.30%`**, Spec `77.01%`, F1 `0.5952`, ROC-AUC **`0.6488`**, CM `{tn:67, fp:20, fn:116, tp:100}`.
- **Root Causes of External Collapse:**
  1. **Severe label/feature semantic shift:** Tehran `Exertional CP` is `0.0%` positive across all 303 patients vs. `37.91%` exercise angina in UCI (`exertional_or_exercise_angina` is SHAP #1 = `0.780`), causing `116` false negatives (`46.30%` sensitivity).
  2. **Prevalence & demographic shift:** CAD rate `55.23% -> 71.29%`, `num__age` PSI `0.2631`, `num__trestbps` PSI `0.3188`, female share `20.9% -> 41.9%`.
  3. **Information ceiling:** Restricting to 5 features omits `oldpeak`, `cp`, `thalach`, `chol`, and resting ECG. (`cross_hospital_generalization.md` proved removing `exang` and adding shared `cp`/`restecg` raised zero-shot Tehran AUC `0.6488 -> 0.7826`, and 5-feat CORAL raised Acc `55.12% -> 62.05%`.)

### 4. XGBoost — `ecg_abnormality_ptbxl`
- **Dataset & Splits:** PTB-XL v1.0.3 + PTB-XL+ v1.0.1 (`21,795` ECGs / `18,868` unique patients), strict PhysioNet `strat_fold` `17,414 / 2,183 / 2,198` (`56.3%` abnormal; Test `1,235` pos / `963` neg; `0` patient overlap).
- **Features & Preprocessing:** `150` raw -> `279` transformed (`10` `PTBXLFeatureEngineer` features + `missingindicator_*` + `12` one-hot sex/noise flags); `height`/`weight` dropped (`>50%` missing).
- **Hyperparameters (`ptbxl_xgboost_deep_reg`):** `n_estimators=420, max_depth=5, learning_rate=0.03, min_child_weight=10, reg_lambda=2.0, subsample=0.8, colsample_bytree=0.85, scale_pos_weight=0.774`, threshold `0.508806`.
- **Metrics:** CV ROC-AUC `0.9623 ± 0.0017`; Val Acc `87.17%` (AUC `0.9501`); Test @ `0.509`: Acc **`86.94%`** (`87.12%` @ `0.50`), Prec `94.38%`, Sens `81.62%`, Spec `93.77%`, F1 `0.8754`, ROC-AUC **`0.9500`**, PR-AUC `0.9659`, CM `{tn:903, fp:60, fn:227, tp:1008}`. Calibration: `isotonic` halved ECE (`0.0430 -> 0.0232`). Selective Bal Acc: **`97.29%`** @ `56.01%` coverage.
- **Root Causes of Performance Ceiling:** Still relies solely on derived Uni-G intervals/amplitudes rather than 12-lead 100 Hz waveforms (`run_ptbxl_waveforms_only.py` `SE-ResNet1D` + multimodal stacking and Iteration-3 LightGBM/CatBoost halted on RAM exhaustion); high collinearity (`617` correlated pairs); `scale_pos_weight=0.774` + `thr=0.5088` tilts toward specificity (`93.77%`) over abnormal sensitivity (`81.62%`, `227` missed abnormal ECGs).

### 5. Soft Voting Ensemble — `z_alizadeh_sani_cad`
- **Dataset & Splits:** UCI Z-Alizadeh Sani (`n=303`), `212 / 45 / 46` (`71.29%` CAD; Test `33` pos / `13` neg).
- **Features & Preprocessing:** `55` raw -> `82` transformed (`5` engineered ratios); ensemble of `opt_logreg_l2_domain` (`C=0.1` + interactions + collinear pruner `0.94`), `opt_logreg_raw_pruned` (`C=0.02, balanced`), and `opt_rf_rfe_selected` (`RFE 14` + `RF depth=8, leaf=4`).
- **Metrics:** CV AUC `0.9338 ± 0.0201`; Val Acc `91.11%` (AUC `0.9255`); Test @ `0.413154`: Acc **`89.13%`** (`84.78%` @ `0.50`), Bal Acc `83.10%`, Prec `88.89%`, Sens **`96.97%`**, Spec **`69.23%`**, F1 `0.9275`, ROC-AUC `0.9068`, CM `{tn:9, fp:4, fn:1, tp:32}`. Calibration: `platt_sigmoid` **degraded** Brier (`0.1064 -> 0.1101`) and ECE (`0.1130 -> 0.1439`).
- **Root Causes of Limited Performance:** `82` features on `212` training rows (`p/n = 0.39`), `71.3%` class imbalance lowering specificity (`69.23%`, `n_neg=13`), wide Bal Acc CI `[67.3%, 94.6%]`, `Exertional CP` constant `0`, and small-sample Platt misfitting.

### 6. Decision Tree — `echo_post_mi_survival_baseline`
- **Dataset & Splits:** UCI Echocardiogram (`131` parsed after line-50 quarantine; `74` with `alive_at_1`), `51 / 11 / 12` (`32.4%` alive; Test `4` pos / `8` neg).
- **Features & Hyperparameters:** `7` raw -> `12` transformed (leaky survival columns excluded); `DecisionTreeClassifier(max_depth=3, min_samples_leaf=5)`, threshold `0.125`.
- **Metrics:** CV AUC `0.7273`; Val Acc `81.82%` (AUC `0.8333`); Test @ `0.125`: Acc **`66.67%`** (**`83.33%`** @ `0.50`), Bal Acc `75.00%`, Prec `50.00%`, Sens `100.0%`, Spec `50.00%`, F1 `0.6667`, ROC-AUC `0.7813`, CM `{tn:4, fp:4, fn:0, tp:4}` (`95%` Acc CI `[41.7%, 91.7%]`). Calibration: `temperature_scaling` worsened ECE (`0.3006 -> 0.3707`).
- **Root Causes:** Severely underpowered (`n=74`, `n_val=11`, `n_test=12`), overfitted threshold (`0.125` tuned on `11` val rows flips 2 test predictions from TN to FP, costing `-16.67 pp` test accuracy), piecewise-constant tree probabilities breaking calibration/selective prediction.

---

## 3. Blocked & Deferred Tasks
- **`acute_mi_vs_panic_attack` (`blocked_clinical_data_required`):** Verified by [`AMI_PANIC_DATASET_REPORT.md`](AMI_PANIC_DATASET_REPORT.md) (`mimic_iv_ed_demo` = `2` AMI / `0` strict panic patients; `impending_panic_symptoms` = outpatient `3,969` person-days with `0` MI; pooling invalid). Full `MIMIC-IV-ED v2.2` / `MC-MED` await user PhysioNet credentialing.
- **`echonet_dynamic_lvef` (`deferred`):** Awaits Stanford AIMI DUA approval (>7 GB video).

---

## 4. Model-by-Model Improvement Plan (Ready for Phase 3)

| Task | Highest-Impact Legitimate Improvements |
| :--- | :--- |
| `ecg_abnormality_ptbxl` | Run memory-safe chunked `LightGBM` + `CatBoost` + `XGBoost` ensemble and chunked/low-memory `SE-ResNet1D` 100 Hz waveform fusion; reduce multicollinearity among 279 features; tune clinical operating point for higher abnormal ECG sensitivity (`>85–88%`) without sacrificing calibration. |
| `heart_disease_harmonized_external` | Drop mismatched `exang` (`0%` in Tehran), align shared non-invasive schema (`age, sex, trestbps, cp, restecg, fbs, thalach/HR proxy`) with continuous-only CORAL + importance weighting (already validated at `0.7826` zero-shot Tehran AUC vs `0.6488`), and train domain-aware conformal/OOD thresholds. |
| `heart_disease_multisite` | Replace site-specific missingness leakage (`drop_missing_indicators=True` variant) or add site-stratified group CV (`StratifiedGroupKFold` by hospital + duplicate signature) + regularized GBDT/stacking and `0.50`/balanced threshold tuning. |
| `heart_disease_cleveland` | Avoid high-variance stacking on `n=212`; benchmark repeated stratified nested CV (`10x5`) with calibrated L2 Logistic Regression / ExtraTrees / shallow regularized gradient boosting + domain feature selection to reduce Val-to-Test gap. |
| `z_alizadeh_sani_cad` | Tighten feature selection (`collinearity + L1/RFE` to `15–20` clinical features for `n=212`), fix calibration overfitting (keep `uncalibrated` or OOF-shrinkage Platt when `n_val < 100`), and tune decision threshold for balanced specificity + sensitivity. |
| `echo_post_mi_survival_baseline` | Keep marked **Exploratory**; stop aggressive threshold fitting (`0.125` on `n_val=11` — enforce regularized `0.50` / prior-constrained threshold), replace single `DecisionTree` with regularized `LogisticRegression` / shallow `RandomForest` + `isotonic`/`uncalibrated` guard so selective abstention does not degrade risk (`0.333 -> 0.500`). |
