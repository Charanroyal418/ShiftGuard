# ShiftGuard Phase 4 — Model Training & Evaluation Comparison Report

- **Execution Mode:** `quick`
- **Research Notice:** Experimental academic prototype; raw model scores are uncalibrated and not clinically validated.

## 1. Selected Models & Final Untouched Test Performance

| Task | Dataset Source | Selected Model | Frozen Threshold | Test ROC-AUC (95% CI) | Test PR-AUC | Test Bal Acc | Test Sensitivity | Test Specificity | Test F1 |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `heart_disease_cleveland` | UCI Heart Disease ID 45 — Cleveland Cohort (n=303) | `random_forest` | 0.5360 | 0.906667 [0.8129, 0.9807] | 0.908101 | 0.864762 | 0.809524 | 0.92 | 0.85 |
| `heart_disease_multisite` | UCI Heart Disease ID 45 — 4 Sites Combined (n=920) | `logistic_regression` | 0.5503 | 0.909542 [0.8658, 0.9535] | 0.928187 | 0.789672 | 0.755814 | 0.823529 | 0.797546 |
| `heart_disease_harmonized_external` | UCI Heart Disease ID 45 (n=920) -> External: UCI Z-Alizadeh Sani ID 412 (n=303) | `gradient_boosting` | 0.5139 | 0.861558 [0.7923, 0.916] | 0.841161 | 0.796623 | 0.753247 | 0.84 | 0.789116 |
| `z_alizadeh_sani_cad` | UCI Z-Alizadeh Sani ID 412 (n=303) | `logistic_regression` | 0.5000 | 0.911422 [0.7879, 0.977] | 0.962624 | 0.831002 | 0.969697 | 0.692308 | 0.927536 |
| `ecg_abnormality_ptbxl` | PhysioNet PTB-XL v1.0.3 + PTB-XL+ v1.0.1 (n=21,795 ECGs / 18,868 matched patients) | `xgboost` | 0.6662 | 0.926786 [0.9163, 0.9377] | 0.952237 | 0.856111 | 0.765182 | 0.94704 | 0.847154 |
| `echo_post_mi_survival_baseline` | UCI Echocardiogram ID 38 (n=74 labeled records after line-50 quarantine) | `decision_tree` | 0.1250 | 0.78125 [0.4444, 1.0] | 0.55 | 0.75 | 1.0 | 0.5 | 0.666667 |

## 2. Candidate Validation Comparison (Pre-Test Selection)

| Task | Model | CV ROC-AUC | Val ROC-AUC | Val PR-AUC | Val Bal Acc | Val Sensitivity | Val Specificity | Time (s) | Status | Best Hyperparameters |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `heart_disease_cleveland` | `dummy` | 0.5 | 0.5 | 0.466667 | 0.5 | 0.0 | 1.0 | 0.002 | `baseline_candidate` | `{"strategy": "prior"}` |
| `heart_disease_cleveland` | `logistic_regression` | 0.894784 | 0.946429 | 0.946381 | 0.863095 | 0.809524 | 0.916667 | 0.339 | `baseline_candidate` | `{"C": 1.0}` |
| `heart_disease_cleveland` | `decision_tree` | 0.853127 | 0.828373 | 0.76815 | 0.77381 | 0.714286 | 0.833333 | 0.259 | `baseline_candidate` | `{"max_depth": 3, "min_samples_leaf": 5}` |
| `heart_disease_cleveland` | `random_forest` | 0.898948 | 0.962302 | 0.967614 | 0.907738 | 0.857143 | 0.958333 | 11.272 | `selected` | `{"max_depth": 8, "min_samples_leaf": 5, "n_estimators": 150}` |
| `heart_disease_cleveland` | `svm_rbf` | 0.895281 | 0.952381 | 0.960717 | 0.886905 | 0.857143 | 0.916667 | 0.328 | `baseline_candidate` | `{"C": 1.0, "gamma": 0.05}` |
| `heart_disease_cleveland` | `gradient_boosting` | 0.89262 | 0.924603 | 0.925145 | 0.818452 | 0.761905 | 0.875 | 4.046 | `baseline_candidate` | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 80}` |
| `heart_disease_cleveland` | `xgboost` | 0.900215 | 0.924603 | 0.919318 | 0.818452 | 0.761905 | 0.875 | 1.275 | `baseline_candidate` | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 80}` |
| `heart_disease_multisite` | `dummy` | 0.5 | 0.5 | 0.54902 | 0.5 | 1.0 | 0.0 | 0.001 | `baseline_candidate` | `{"strategy": "prior"}` |
| `heart_disease_multisite` | `logistic_regression` | 0.8934 | 0.889406 | 0.92337 | 0.798654 | 0.785714 | 0.811594 | 0.306 | `selected` | `{"C": 0.1}` |
| `heart_disease_multisite` | `decision_tree` | 0.865414 | 0.840752 | 0.831078 | 0.746636 | 0.797619 | 0.695652 | 0.124 | `baseline_candidate` | `{"max_depth": 5, "min_samples_leaf": 10}` |
| `heart_disease_multisite` | `random_forest` | 0.887311 | 0.867667 | 0.895931 | 0.782867 | 0.797619 | 0.768116 | 8.511 | `baseline_candidate` | `{"max_depth": 4, "min_samples_leaf": 2, "n_estimators": 150}` |
| `heart_disease_multisite` | `svm_rbf` | 0.886281 | 0.877847 | 0.911201 | 0.769669 | 0.785714 | 0.753623 | 1.786 | `baseline_candidate` | `{"C": 1.0, "gamma": "scale"}` |
| `heart_disease_multisite` | `gradient_boosting` | 0.890985 | 0.866891 | 0.89865 | 0.769669 | 0.785714 | 0.753623 | 9.628 | `baseline_candidate` | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 80}` |
| `heart_disease_multisite` | `xgboost` | 0.891958 | 0.870083 | 0.905332 | 0.769669 | 0.785714 | 0.753623 | 1.942 | `baseline_candidate` | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 80}` |
| `heart_disease_harmonized_external` | `dummy` | 0.5 | 0.5 | 0.602564 | 0.5 | 1.0 | 0.0 | 0.001 | `baseline_candidate` | `{"strategy": "prior"}` |
| `heart_disease_harmonized_external` | `logistic_regression` | 0.826628 | 0.827042 | 0.864351 | 0.767673 | 0.712766 | 0.822581 | 0.149 | `baseline_candidate` | `{"C": 5.0}` |
| `heart_disease_harmonized_external` | `decision_tree` | 0.764673 | 0.803706 | 0.821146 | 0.727865 | 0.617021 | 0.83871 | 0.077 | `baseline_candidate` | `{"max_depth": 3, "min_samples_leaf": 5}` |
| `heart_disease_harmonized_external` | `random_forest` | 0.821791 | 0.822066 | 0.860324 | 0.746225 | 0.702128 | 0.790323 | 5.947 | `baseline_candidate` | `{"max_depth": 4, "min_samples_leaf": 2, "n_estimators": 150}` |
| `heart_disease_harmonized_external` | `svm_rbf` | 0.817397 | 0.804564 | 0.842404 | 0.757035 | 0.691489 | 0.822581 | 0.822 | `baseline_candidate` | `{"C": 5.0, "gamma": 0.05}` |
| `heart_disease_harmonized_external` | `gradient_boosting` | 0.809322 | 0.833905 | 0.882739 | 0.75652 | 0.787234 | 0.725806 | 3.997 | `selected` | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 80}` |
| `heart_disease_harmonized_external` | `xgboost` | 0.81515 | 0.827042 | 0.863575 | 0.75652 | 0.787234 | 0.725806 | 1.358 | `baseline_candidate` | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 80}` |
| `z_alizadeh_sani_cad` | `dummy` | 0.5 | 0.5 | 0.711111 | 0.5 | 1.0 | 0.0 | 0.0 | `baseline_candidate` | `{"strategy": "prior"}` |
| `z_alizadeh_sani_cad` | `logistic_regression` | 0.916793 | 0.915865 | 0.955977 | 0.891827 | 0.9375 | 0.846154 | 0.458 | `selected` | `{"C": 0.1}` |
| `z_alizadeh_sani_cad` | `decision_tree` | 0.865551 | 0.850962 | 0.911697 | 0.790865 | 0.8125 | 0.769231 | 0.204 | `baseline_candidate` | `{"max_depth": 5, "min_samples_leaf": 10}` |
| `z_alizadeh_sani_cad` | `random_forest` | 0.921121 | 0.879808 | 0.941089 | 0.737981 | 0.9375 | 0.538462 | 10.339 | `baseline_candidate` | `{"max_depth": 8, "min_samples_leaf": 2, "n_estimators": 150}` |
| `z_alizadeh_sani_cad` | `svm_rbf` | 0.903914 | 0.872596 | 0.935802 | 0.760817 | 0.90625 | 0.615385 | 0.275 | `baseline_candidate` | `{"C": 5.0, "gamma": "scale"}` |
| `z_alizadeh_sani_cad` | `gradient_boosting` | 0.916509 | 0.882212 | 0.951159 | 0.768029 | 0.84375 | 0.692308 | 7.33 | `baseline_candidate` | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 80}` |
| `z_alizadeh_sani_cad` | `xgboost` | 0.914653 | 0.862981 | 0.938639 | 0.822115 | 0.875 | 0.769231 | 2.045 | `baseline_candidate` | `{"learning_rate": 0.05, "max_depth": 2, "n_estimators": 80}` |
| `ecg_abnormality_ptbxl` | `dummy` | 0.5 | 0.5 | 0.562529 | 0.5 | 1.0 | 0.0 | 0.002 | `baseline_candidate` | `{"strategy": "prior"}` |
| `ecg_abnormality_ptbxl` | `logistic_regression` | 0.922761 | 0.909435 | 0.936575 | 0.831774 | 0.807003 | 0.856545 | 14.085 | `baseline_candidate` | `{"C": 1.0}` |
| `ecg_abnormality_ptbxl` | `random_forest` | 0.937657 | 0.925535 | 0.945465 | 0.856903 | 0.82899 | 0.884817 | 32.673 | `baseline_candidate` | `{"max_depth": 14, "min_samples_leaf": 5, "n_estimators": 100}` |
| `ecg_abnormality_ptbxl` | `linear_svc_calibrated` | 0.923049 | 0.90892 | 0.936128 | 0.83253 | 0.805375 | 0.859686 | 88.366 | `baseline_candidate` | `{"estimator__C": 1.0}` |
| `ecg_abnormality_ptbxl` | `hist_gradient_boosting` | 0.942456 | 0.926397 | 0.94901 | 0.859637 | 0.835505 | 0.88377 | 25.299 | `baseline_candidate` | `{"learning_rate": 0.08, "max_depth": 6, "max_iter": 120}` |
| `ecg_abnormality_ptbxl` | `xgboost` | 0.943548 | 0.927547 | 0.949113 | 0.85731 | 0.837134 | 0.877487 | 15.776 | `selected` | `{"learning_rate": 0.08, "max_depth": 6, "n_estimators": 120, "subsample": 0.8}` |
| `echo_post_mi_survival_baseline` | `dummy` | 0.5 | 0.5 | 0.272727 | 0.5 | 0.0 | 1.0 | 0.003 | `baseline_candidate` | `{"strategy": "prior"}` |
| `echo_post_mi_survival_baseline` | `logistic_regression` | 0.792424 | 0.625 | 0.444444 | 0.4375 | 0.0 | 0.875 | 0.162 | `baseline_candidate` | `{"C": 0.1}` |
| `echo_post_mi_survival_baseline` | `decision_tree` | 0.727273 | 0.833333 | 0.644444 | 0.770833 | 0.666667 | 0.875 | 0.123 | `selected` | `{"max_depth": 3, "min_samples_leaf": 5}` |
| `echo_post_mi_survival_baseline` | `random_forest` | 0.814141 | 0.666667 | 0.5 | 0.604167 | 0.333333 | 0.875 | 13.028 | `baseline_candidate` | `{"max_depth": 4, "min_samples_leaf": 5, "n_estimators": 150}` |

## 3. External Validation & Imbalance Studies

- **Imbalance CV Comparison (`heart_disease_cleveland`):**
  - `unweighted` (logistic_regression): CV ROC-AUC=0.8948, PR-AUC=0.8896, Sensitivity=0.7522, Precision=0.8905
  - `class_weight` (logistic_regression): CV ROC-AUC=0.8956, PR-AUC=0.8904, Sensitivity=0.7831, Precision=0.846
  - `smote_train_only` (logistic_regression): CV ROC-AUC=0.8956, PR-AUC=0.8912, Sensitivity=0.7831, Precision=0.8737
- **External Cohort (`heart_disease_harmonized_external` -> `z_alizadeh_sani_tehran_harmonized`, n=303):** ROC-AUC=0.648813, PR-AUC=0.809234, Balanced Acc=0.616539, Sensitivity=0.462963, Specificity=0.770115, F1=0.595238.
- **Imbalance CV Comparison (`z_alizadeh_sani_cad`):**
  - `unweighted` (logistic_regression): CV ROC-AUC=0.9006, PR-AUC=0.9582, Sensitivity=0.8937, Precision=0.895
  - `class_weight` (logistic_regression): CV ROC-AUC=0.9, PR-AUC=0.9579, Sensitivity=0.8342, Precision=0.9078
  - `smote_train_only` (logistic_regression): CV ROC-AUC=0.9066, PR-AUC=0.9609, Sensitivity=0.8541, Precision=0.9225
- **Imbalance CV Comparison (`echo_post_mi_survival_baseline`):**
  - `unweighted` (logistic_regression): CV ROC-AUC=0.7449, PR-AUC=0.6611, Sensitivity=0.5444, Precision=0.5683
  - `class_weight` (logistic_regression): CV ROC-AUC=0.7449, PR-AUC=0.6616, Sensitivity=0.6, Precision=0.537
  - `smote_train_only` (logistic_regression): CV ROC-AUC=0.7545, PR-AUC=0.6782, Sensitivity=0.6, Precision=0.5778

## 4. Blocked & Deferred Tasks

- **`acute_mi_vs_panic_attack`** (`blocked_clinical_data_required`): BLOCKED — CLINICAL DATA REQUIRED. ShiftGuard refuses to relabel non-CAD patients as panic attacks, substitute chronic CAD for acute AMI, or fabricate clinical labels. Requires IRB-approved acute ED registry.
- **`echonet_dynamic_lvef`** (`deferred`): Deferred pending Stanford AIMI DUA approval and video archive acquisition.
