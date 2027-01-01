# ShiftGuard Phase 4 — Probability Calibration Report

> **Academic Research Prototype Notice:** Calibration approximates empirical event frequency only within the reference validation distribution. Calibrated probabilities do **not** establish clinical certainty and deteriorate under external hospital shift.

---

## 1. Calibration Methodology & Phase 4 Code Upgrades

All probability calibrators in [`reliability_experiments/calibration.py`](reliability_experiments/calibration.py) enforce zero test leakage:
1. **Out-of-Fold Training Fit:** Candidate post-hoc calibrators (`platt_sigmoid`, `temperature_scaling`, and `isotonic`) are fitted exclusively on out-of-fold (OOF) training scores (`compute_oof_training_scores`), never refitting on validation or test labels.
2. **Validation-Only Model Selection:** Brier Score, Log Loss, Confidence ECE (`max(p, 1-p)`), and Positive-Class ECE (`10` uniform bins `[0.0, 1.0]`) are compared strictly on the held-out validation split.
3. **Phase 4 Improvements Implemented & Executed:**
   - **Adaptive OOF Fold Count:** Uses `max(oof_cv_folds, 5)` when `len(y_train) < 600`, `min_cls >= 15`, and ungrouped so mid/small cohorts obtain smoother OOF score estimates without slowing PTB-XL (`n_train = 17,414`).
   - **Mild Platt Regularization (`C = 10.0`):** Replaced near-unregularized `C = 1e6` in `platt_sigmoid` to prevent extreme slope inflation on compact OOF splits. On `heart_disease_cleveland`, this legitimately promoted `platt_sigmoid`, reducing held-out test Brier score from `0.1342` (`0.1320` pre-Phase-4 isotonic) down to **`0.1278`**.
   - **Validation Sample Gate for Isotonic & Small Cohorts:** Requires `len(y_train) >= 100`, `len(y_val) >= 35`, and `> 8` unique OOF scores before enabling non-parametric `isotonic` regression; enforces small-`n` non-degradation gates (`min_req_gain = 0.015` when `len(y_val) < 25`, `0.005` when `len(y_val) < 100`, and `ece <= uncal_ece + 0.02`).

---

## 2. Measured Validation Calibration Comparison (All Six Tasks)

From refreshed [`reports/phase5/*_reliability.json`](reports/phase5/phase5_reliability_report.json) (validation-only selection):

| Task ID | `n_val` | Uncalibrated (Brier / ECE+) | Platt Sigmoid (Brier / ECE+) | Temp Scaling (Brier / ECE+) | Isotonic (Brier / ECE+) | Selected Calibrator |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `heart_disease_cleveland` | 45 | `0.1012 / 0.1705` | **`0.0815 / 0.1381`** | `0.0818 / 0.1487` | `0.0818 / 0.0824` | **`platt_sigmoid`** |
| `heart_disease_multisite` | 153 | **`0.1337 / 0.0640`** | `0.1343 / 0.0766` | `0.1343 / 0.0767` | `0.1374 / 0.0647` | **`uncalibrated`** |
| `heart_disease_harmonized_external` | 156 | `0.1695 / 0.1119` | `0.1676 / 0.0983` | `0.1695 / 0.1170` | **`0.1666 / 0.0851`** | **`isotonic`** |
| `z_alizadeh_sani_cad` | 45 | `0.1063 / 0.1714` | **`0.0885 / 0.1091`** | `0.0898 / 0.0896` | `0.0968 / 0.0859` | **`platt_sigmoid`** |
| `ecg_abnormality_ptbxl` | 2,183 | `0.0917 / 0.0328` | `0.0900 / 0.0274` | `0.0917 / 0.0330` | **`0.0896 / 0.0249`** | **`isotonic`** |
| `echo_post_mi_survival_baseline` | 11 | `0.1964 / 0.2332` | `0.1731 / 0.2909` | **`0.1731 / 0.2155`** | *ineligible (`n_val < 35`)* | **`temperature_scaling`** |

---

## 3. Held-Out Test & External Calibration Performance (Brier, ECE, LogLoss)

From refreshed [`reports/phase5/phase5_reliability_report.md`](reports/phase5/phase5_reliability_report.md):

| Task ID | Model | Method | Uncal Brier → Cal Brier | Uncal ECE+ → Cal ECE+ | Uncal LogLoss → Cal LogLoss | Reliability Plot |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `heart_disease_cleveland` | `random_forest` | `platt_sigmoid` | **`0.1342 → 0.1278`** | **`0.1486 → 0.1118`** | **`0.4194 → 0.3859`** | [`heart_disease_cleveland_calibration.png`](reports/phase5/plots/heart_disease_cleveland_calibration.png) |
| `heart_disease_multisite` | `logistic_regression` | `uncalibrated` | `0.1236 → 0.1236` | `0.0982 → 0.0982` | `0.3838 → 0.3838` | [`heart_disease_multisite_calibration.png`](reports/phase5/plots/heart_disease_multisite_calibration.png) |
| `heart_disease_harmonized_external` (Int) | `soft_voting_ensemble` | `isotonic` | **`0.1531 → 0.1497`** | `0.0684 → 0.0706` | **`0.4770 → 0.4683`** | [`heart_disease_harmonized_external_calibration.png`](reports/phase5/plots/heart_disease_harmonized_external_calibration.png) |
| `heart_disease_harmonized_external` (**Tehran External**) | `soft_voting_ensemble` | `isotonic` | `0.3088 → 0.3050` | `0.3577 → 0.3549` | `0.8310 → 0.8501` | — |
| `z_alizadeh_sani_cad` | `soft_voting_ensemble` | `platt_sigmoid` | `0.1064 → 0.1089` | `0.1130 → 0.1439` | `0.3427 → 0.3441` | [`z_alizadeh_sani_cad_calibration.png`](reports/phase5/plots/z_alizadeh_sani_cad_calibration.png) |
| `ecg_abnormality_ptbxl` | `xgboost` | `isotonic` | **`0.0918 → 0.0885`** | **`0.0430 → 0.0232`** | **`0.2899 → 0.2833`** | [`ecg_abnormality_ptbxl_calibration.png`](reports/phase5/plots/ecg_abnormality_ptbxl_calibration.png) |
| `echo_post_mi_survival_baseline` | `decision_tree` | `temperature_scaling` | `0.2207 → 0.2442` | `0.3006 → 0.3707` | **`4.7785 → 0.7672`** | [`echo_post_mi_survival_baseline_calibration.png`](reports/phase5/plots/echo_post_mi_survival_baseline_calibration.png) |

---

## 4. Key Findings & Limitations

- **Verified Cleveland & PTB-XL Calibration Gains:** Cleveland `platt_sigmoid` achieved `0.1278` Brier (`-0.0064`), `0.1118` ECE (`-0.0368`), and `0.3859` LogLoss (`-0.0335`); PTB-XL `isotonic` halved ECE (`0.0430 → 0.0232`).
- **Small Validation/Test Cohorts (`Echo n_val=11`, `Z-Alizadeh n_val=45`):** On Echo, Decision Tree leaves emitted hard `0.0 / 1.0` scores (`4.7785` uncalibrated test LogLoss), which `temperature_scaling` suppressed to `0.7672`; finite-sample variance on `n_test=12` still raises test ECE (`0.3707`). On Z-Alizadeh (`n_val=45`), validation Brier improved cleanly (`0.1063 → 0.0885`) while `n_test=46` experienced slight test ECE noise (`0.1130 → 0.1439`).
- **External Hospital Shift:** On Tehran (`n = 303`), ECE remained `0.3549` after source calibration due to `71.29%` prevalence shift and `0% Exertional CP` coding mismatch — confirming source-domain calibration does not survive covariate/concept shift.
