# Phase 4 — Model Training, Baseline Comparison, Optimization & Evaluation

> **Clinical & Academic Research Disclaimer:** ShiftGuard is an academic research prototype. **None** of the trained models, raw probabilities, or validation-derived research thresholds are clinically validated diagnostic tools. Do not use any ShiftGuard output to diagnose disease, triage acute chest pain, or override emergency medical evaluation.

---

## 1. Supported Prediction Tasks & Scope Boundaries

| Task ID | Task Name | Modality | Dataset Source | Status | Selection Metric |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `heart_disease_cleveland` | Chronic CAD Classification | Tabular (`29` feats) | UCI Heart Disease ID 45 — Cleveland (`212/45/46`) | **Supported** | Validation `roc_auc` |
| `heart_disease_multisite` | Multi-Site Chronic CAD | Tabular (`41` feats) | UCI ID 45 — 4 Hospitals (`613/153/154`) | **Supported** | Validation `roc_auc` |
| `heart_disease_harmonized_external` | Cross-Cohort Harmonized CAD + External Test | Tabular (`11` feats) | UCI 4 Sites (`612/156/152`) → Z-Alizadeh (`303`) | **Supported** | Validation `roc_auc` |
| `z_alizadeh_sani_cad` | Comprehensive CAD (Tehran Cohort) | Tabular (`82` feats) | UCI Z-Alizadeh Sani ID 412 (`212/45/46`) | **Supported** | Validation `roc_auc` |
| `ecg_abnormality_ptbxl` | 12-Lead Resting ECG Abnormality Screening | Structured ECG (`160` feats) | PTB-XL v1.0.3 + Uni-G (`17,414/2,183/2,198`) | **Supported** | Validation `roc_auc` |
| `echo_post_mi_survival_baseline` | Exploratory Post-MI 1-Yr Survival | Tabular ECHO (`12` feats) | UCI Echocardiogram ID 38 (`51/11/12`, `n=74`) | **Exploratory (Low Sample)** | Validation `roc_auc` |
| `echonet_dynamic_lvef` | Video / LVEF Echocardiography | Video + EF targets | Stanford AIMI EchoNet-Dynamic | **Deferred** | — |
| `acute_mi_vs_panic_attack` | Acute Heart Attack vs. Panic Attack | Multimodal Acute ED | Unavailable (no paired clinical dataset) | **BLOCKED — CLINICAL DATA REQUIRED** | — |

> **Task Integrity:** General heart disease (`num > 0`, angiographic chronic CAD) is never labeled as acute myocardial infarction, resting ECG screening (`NORM` vs abnormal) cannot rule out NSTEMI, and negative CAD records are never relabeled as panic attacks.

---

## 2. Training, Tuning & Leakage Prevention Protocol
1. **Artifact & Split Reuse:** Consumes Phase 3 `X_{train,val,test}.npy`, `y_{train,val,test}.npy`, and `preprocessor.joblib` from `datasets/processed/model_ready/<bundle>/`.
2. **Hyperparameter Optimization (`configs/phase4_training.json`):**
   - Executed strictly on **`train`** via cross-validation (`3` folds in `quick` mode; `5` folds / `4` for PTB-XL in `full` mode, fixed `random_state=42`).
   - **PTB-XL Patient-Aware CV:** Uses `StratifiedGroupKFold` grouped strictly by `patient_id` across `15,022` unique training patients (`17,414` ECGs).
   - **Zero Test/Val Leakage:** `val` is used exclusively for candidate model selection and research threshold optimization; `test` and external `z_alizadeh_sani` remain untouched until final frozen evaluation.
3. **Class Imbalance Comparison (`model_training/imbalance.py`):** Evaluates `unweighted`, `class_weight="balanced"`, and fold-only `SMOTE` (`imblearn.pipeline.Pipeline`, never touching validation folds or val/test splits) on `heart_disease_cleveland`, `z_alizadeh_sani_cad`, and `echo_post_mi_survival_baseline`.
4. **Decision Threshold Policy:** Selected strictly on validation predictions by maximizing balanced accuracy subject to validation sensitivity $\ge 0.75$ (marked explicitly as an uncalibrated research threshold), then frozen before test evaluation.
5. **Bootstrap Confidence Intervals:** `400` bootstrap resamples (`seed=42`) on untouched test predictions; PTB-XL uses **patient-clustered bootstrap** over `1,904` unique test patients.

---

## 3. Observed Experimental Results (`--mode quick`)

| Task | Selected Model | Selected Hyperparameters | Train+Tune Time (s) | Val ROC-AUC | Frozen Thr | Test ROC-AUC [95% CI] | Test PR-AUC | Test Bal Acc | Test Sens | Test Spec | Test F1 | Test CM `(TN, FP, FN, TP)` |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `heart_disease_cleveland` | `random_forest` | `{"max_depth": 8, "min_samples_leaf": 5, "n_estimators": 150}` | 11.272 | 0.9623 | 0.5360 | 0.9067 [0.8129, 0.9807] | 0.9081 | 0.8648 | 0.8095 | 0.9200 | 0.8500 | `(23, 2, 4, 17)` |
| `heart_disease_multisite` | `logistic_regression` | `{"C": 0.1}` | 0.306 | 0.8894 | 0.5503 | 0.9095 [0.8658, 0.9535] | 0.9282 | 0.7897 | 0.7558 | 0.8235 | 0.7975 | `(56, 12, 21, 65)` |
| `heart_disease_harmonized_external` | `gradient_boosting` | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 80}` | 3.997 | 0.8339 | 0.5139 | 0.8616 [0.7923, 0.9160] | 0.8412 | 0.7966 | 0.7532 | 0.8400 | 0.7891 | `(63, 12, 19, 58)` |
| `z_alizadeh_sani_cad` | `logistic_regression` | `{"C": 0.1}` | 0.458 | 0.9159 | 0.5000 | 0.9114 [0.7879, 0.9770] | 0.9626 | 0.8310 | 0.9697 | 0.6923 | 0.9275 | `(9, 4, 1, 32)` |
| `ecg_abnormality_ptbxl` | `xgboost` | `{"learning_rate": 0.08, "max_depth": 6, "n_estimators": 120, "subsample": 0.8}` | 15.776 | 0.9275 | 0.6662 | 0.9268 [0.9163, 0.9377] | 0.9522 | 0.8561 | 0.7652 | 0.9470 | 0.8472 | `(912, 51, 290, 945)` |
| `echo_post_mi_survival_baseline` | `decision_tree` | `{"max_depth": 3, "min_samples_leaf": 5}` | 0.123 | 0.8333 | 0.1250 | 0.7813 [0.4444, 1.0000] | 0.5500 | 0.7500 | 1.0000 | 0.5000 | 0.6667 | `(4, 4, 0, 4)` |

### Independent External Validation Finding (`heart_disease_harmonized_external`)
Applying the frozen UCI-trained `gradient_boosting` model (`C=UCI harmonized 5 features`, `threshold=0.5139`) out-of-sample onto the independent Tehran hospital cohort (`z_alizadeh_sani_tehran_harmonized`, `n=303`, `216` positive / `87` negative) yielded:
- **ROC-AUC:** `0.6488` | **PR-AUC:** `0.8092` | **Balanced Accuracy:** `0.6165` | **Sensitivity:** `0.4630` | **Specificity:** `0.7701` | **F1:** `0.5952` (`TN=67, FP=20, FN=116, TP=100`).
- **Key Takeaway:** Performance dropped substantially under cross-hospital cohort shift and coarse angina harmonization (`Sensitivity 0.7532 -> 0.4630`), directly motivating **Phase 5** uncertainty estimation, calibration, distribution-shift detection, and selective abstention.

---

## 4. Model Cards (Selected Models)

1. **`heart_disease_cleveland` (`random_forest`, `phase4-quick-4fce4fa2`)**
   - *Intended Use:* Academic benchmarking on standardized UCI Cleveland chronic CAD variables (`29` transformed features).
   - *Limitations:* Small test size (`n=46`); uncalibrated probabilities; cannot be used for acute MI triage or clinical decisions.
2. **`heart_disease_multisite` (`logistic_regression`, `phase4-quick-a34112b1`)**
   - *Intended Use:* Multi-center generalization baseline across 4 UCI hospitals (`41` features including missingness indicators).
   - *Limitations:* Missingness indicators may encode hospital ordering patterns (`ca`/`thal` missing >90% outside Cleveland).
3. **`heart_disease_harmonized_external` (`gradient_boosting`, `phase4-quick-161f995e`)**
   - *Intended Use:* Cross-cohort transportability study (`11` harmonized non-invasive features) evaluated against external Tehran cohort.
   - *Limitations:* Severe external sensitivity drop (`0.4630`) demonstrates unreliability without Phase 5 shift detection & abstention.
4. **`z_alizadeh_sani_cad` (`logistic_regression`, `phase4-quick-b552a4bf`)**
   - *Intended Use:* High-dimensional tabular + blood + TTE benchmark (`82` features, Tehran single center).
   - *Limitations:* High CAD prevalence (`71.3%`) and single-center origin; moderate specificity (`0.6923`) on `n=46` test set.
5. **`ecg_abnormality_ptbxl` (`xgboost`, `phase4-quick-cdca3fe0`)**
   - *Intended Use:* Structured 12-lead resting ECG screening (`NORM` vs abnormal SCP statement) on `160` Uni-G & quality features.
   - *Limitations:* Uses extracted Uni-G intervals rather than raw WFDB signals; cannot rule out acute NSTEMI; uncalibrated scores.
6. **`echo_post_mi_survival_baseline` (`decision_tree`, `phase4-quick-75aab7a1`)**
   - *Intended Use:* Exploratory minimal post-MI tabular benchmark (`n=74` labeled).
   - *Limitations:* **Very high variance** (`test n=12`, ROC-AUC 95% CI `[0.4444, 1.0000]`); not suitable for any clinical deployment.

---

## 5. Artifacts, Commands & Phase 5 Readiness
- **Saved Models:** `saved_models/<task_id>/selected_model/{model_bundle.joblib, model_metadata.json, feature_names.json, label_mapping.json, test_predictions.csv}` + candidate bundles under `candidates/`.
- **Reports & Visuals:** `reports/phase4/phase4_summary.json`, `reports/phase4/phase4_comparison_report.md`, `reports/phase4/experiments.{csv,json}`, and PNG curves/heatmaps in `reports/phase4/plots/`.
- **Reproduce Commands:**
  ```powershell
  python scripts\list_tasks.py
  python scripts\run_phase4_pipeline.py --mode quick
  python scripts\evaluate_saved_model.py --task heart_disease_cleveland --split test
  python -m pytest tests\ -v
  ```
- **Phase 5 Interface Ready:** Every `ShiftGuardModelBundle` exposes `.predict()`, `.predict_proba()`, `.decision_score()`, `.validate_raw_input()`, `.get_metadata()`, frozen thresholds, and explicit `probability_calibration_status="uncalibrated_raw_scores_phase5_pending"`.
