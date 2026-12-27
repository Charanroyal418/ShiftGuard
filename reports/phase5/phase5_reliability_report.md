# ShiftGuard Phase 5 — Model Reliability & Selective Prediction Report

- **Mode:** `quick` | **Policy Version:** `shiftguard-rel-v1.0`
- **Disclosure:** Calibrators fitted on OOF(train); OOD/abstention thresholds tuned strictly on validation; `test` outcomes are exploratory evaluation on the previously evaluated Phase 4 test split.

## 1. Calibration Comparison (Test Before vs. After Selected Method)

| Task | Model | Selected Calibrator | Uncal Brier | Cal Brier | Uncal ECE | Cal ECE | Uncal LogLoss | Cal LogLoss |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `heart_disease_cleveland` | `random_forest` | `isotonic` | 0.134186 | 0.132046 | 0.14859 | 0.112782 | 0.419372 | 0.388997 |
| `heart_disease_multisite` | `logistic_regression` | `uncalibrated` | 0.123618 | 0.123618 | 0.098174 | 0.098174 | 0.383778 | 0.383778 |
| `heart_disease_harmonized_external` | `gradient_boosting` | `temperature_scaling` | 0.152376 | 0.150829 | 0.071046 | 0.06156 | 0.476867 | 0.472131 |
| `z_alizadeh_sani_cad` | `logistic_regression` | `temperature_scaling` | 0.100776 | 0.101298 | 0.102152 | 0.112915 | 0.321486 | 0.328353 |
| `ecg_abnormality_ptbxl` | `xgboost` | `platt_sigmoid` | 0.105083 | 0.104862 | 0.024772 | 0.02448 | 0.331403 | 0.330076 |
| `echo_post_mi_survival_baseline` | `decision_tree` | `temperature_scaling` | 0.220716 | 0.244224 | 0.300595 | 0.370665 | 4.778461 | 0.767212 |

## 2. Policy Ablation Summary (Baseline vs. Combined Reliability Policy)

| Task | Baseline Acc Risk | Combined Policy Coverage | Combined Balanced Acc | Combined Error Risk | Conformal Cov (90% Target) | OOD AUROC |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `heart_disease_cleveland` | 0.1304 | 0.6087 | 0.892857 | 0.1071 | 0.913 (size=1.3043) | 1.0 (SYNTHETIC_2.5SD_SHIFT) |
| `heart_disease_multisite` | 0.2143 | 0.5195 | 0.963492 | 0.0375 | 0.9221 (size=1.2468) | 1.0 (SYNTHETIC_2.5SD_SHIFT) |
| `heart_disease_harmonized_external` | 0.2039 | 0.6776 | 0.864773 | 0.1359 | 0.9211 (size=1.3618) | 1.0 (GENUINE_EXTERNAL_TEHRAN_OOD) |
| `z_alizadeh_sani_cad` | 0.1087 | 0.7826 | 0.85 | 0.0833 | 0.8913 (size=1.0652) | 1.0 (SYNTHETIC_2.5SD_SHIFT) |
| `ecg_abnormality_ptbxl` | 0.1551 | 0.5259 | 0.956961 | 0.045 | 0.9035 (size=1.116) | 0.9973 (SYNTHETIC_2.5SD_SHIFT) |
| `echo_post_mi_survival_baseline` | 0.3333 | 0.6667 | 0.714286 | 0.5 | deferred_insufficient_calibration_samples | 1.0 (SYNTHETIC_2.5SD_SHIFT) |

## 3. Blocked & Deferred Tasks

- **`acute_mi_vs_panic_attack`** (`blocked_clinical_data_required`): BLOCKED — CLINICAL DATA REQUIRED. ShiftGuard refuses to relabel non-CAD patients as panic attacks, substitute chronic CAD for acute AMI, or fabricate clinical labels. Requires IRB-approved acute ED registry.
- **`echonet_dynamic_lvef`** (`deferred`): Deferred pending Stanford AIMI DUA approval and video archive acquisition.
