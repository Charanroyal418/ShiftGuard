# ShiftGuard — Model Reliability & Selective Prediction Report

> **Verified Phase 5 Refresh:** Metrics below come directly from the latest executed `reports/phase5/phase5_reliability_report.md` (`mode=quick`) on the current active models (`restore_stronger_baselines.py` + `opt-v3` `z_alizadeh_sani_cad` + `opt-v2` 279-feature `ecg_abnormality_ptbxl`).

---

## 1. Reliability Pipeline Mechanisms (`reliability_experiments/`)

1. **Input Schema & Clinical Quality Assessment (`ood.py`):** Checks required raw columns, physiological plausibility bounds, excessive missingness (`max_missing_fraction_allowed = 0.35`), and ECG acquisition flags (`max_ecg_noise_flags_allowed = 2`), rejecting corrupt/incomplete inputs as `INVALID_INPUT` or `ABSTAINED`.
2. **Probability Calibration (`calibration.py`):** Evaluates **Platt Sigmoid**, **Isotonic** (only when `n >= 100`), **Temperature Scaling**, and **Uncalibrated** using 3-fold OOF training predictions and selects on validation Brier/LogLoss/ECE (`n_ece_bins = 10`).
3. **Predictive Uncertainty (`uncertainty.py`):** Normalized Shannon predictive entropy compared against a validation-tuned entropy cutoff (`min_target_coverage = 0.60`, `max_allowed_coverage_collapse = 0.40`).
4. **Out-of-Distribution Detection (`ood.py`):** Ledoit-Wolf regularized **Mahalanobis Distance** (`quantile = 0.95`) combined with **Isolation Forest** (`quantile = 0.95`) fitted strictly on in-distribution training/validation covariates.
5. **Split Conformal Prediction (`conformal.py`):** Target `90%` coverage (`alpha = 0.10`) fitted on `validation` when `n_val >= 30` (explicitly deferred on `echo_post_mi_survival_baseline` where `n_val = 11 < 30`).

---

## 2. Verified Calibration Comparison (Phase 5 Benchmark)

| Task ID | Model Evaluated | Selected Calibrator | Uncal Brier | Cal Brier | Uncal ECE | Cal ECE | Uncal LogLoss | Cal LogLoss |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `heart_disease_cleveland` | `random_forest` | `isotonic` | 0.134186 | **0.132046** | 0.148590 | **0.112782** | 0.419372 | **0.388997** |
| `heart_disease_multisite` | `logistic_regression` | `uncalibrated` | 0.123618 | 0.123618 | 0.098174 | 0.098174 | 0.383778 | 0.383778 |
| `heart_disease_harmonized_external` | `gradient_boosting` | `temperature_scaling` | 0.152376 | **0.150829** | 0.071046 | **0.061560** | 0.476867 | **0.472131** |
| `z_alizadeh_sani_cad` | `logistic_regression` | `platt_sigmoid` | **0.106417** | 0.110119 | 0.112965 | 0.143949 | **0.342711** | 0.348692 |
| `ecg_abnormality_ptbxl` | `xgboost` (279 feat) | `isotonic` | 0.091797 | **0.088475** | 0.042996 | **0.023182** | 0.289879 | **0.283314** |
| `echo_post_mi_survival_baseline` | `decision_tree` | `temperature_scaling` | 0.220716 | 0.244224 | 0.300595 | 0.370665 | 4.778461 | **0.767212** |

---

## 3. Selective Prediction, Conformal Coverage & OOD Separation

| Task ID | Baseline Acc Risk | Combined Policy Coverage | Selective Balanced Acc | Combined Error Risk | Conformal Cov (`alpha=0.10`) | OOD AUROC |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `heart_disease_cleveland` | 0.1304 | 60.87% | **89.29%** | 0.1071 | 0.9130 (avg set `1.3043`) | 1.0000 (`SYNTHETIC_2.5SD_SHIFT`) |
| `heart_disease_multisite` | 0.2143 | 51.95% | **96.35%** | **0.0375** | 0.9221 (avg set `1.2468`) | 1.0000 (`SYNTHETIC_2.5SD_SHIFT`) |
| `heart_disease_harmonized_external` | 0.2039 | 67.76% | **86.48%** | 0.1359 | 0.9211 (avg set `1.3618`) | 0.5823 (`GENUINE_EXTERNAL_TEHRAN_OOD`) |
| `z_alizadeh_sani_cad` | 0.1087 | **89.13%** | **85.78%** | 0.0976 | 0.9130 (avg set `1.1087`) | 1.0000 (`SYNTHETIC_2.5SD_SHIFT`) |
| `ecg_abnormality_ptbxl` | 0.1306 | 56.01% | **97.29%** | **0.0292** | 0.9031 (avg set `1.0541`) | 0.9973 (`SYNTHETIC_2.5SD_SHIFT`) |
| `echo_post_mi_survival_baseline` | 0.3333 | 66.67% | 71.43% | 0.5000 | `deferred_insufficient_calibration_samples` | 1.0000 (`SYNTHETIC_2.5SD_SHIFT`) |

> **Important Distinction:** Selective balanced accuracy (`95.70%` on PTB-XL and `96.35%` on Multisite) reflects accuracy **only on the accepted subset** (`~52–53%` coverage) after abstaining on uncertain, missing-feature, or OOD inputs — never overall un-abstained accuracy.
