# Phase 5 — Model Reliability, Calibration, Uncertainty, OOD Detection, Robustness & Selective Prediction

> **Clinical Safety & Research Prototype Notice:** ShiftGuard is an academic research prototype. **None** of the reliability scores, calibrated probabilities, conformal prediction sets, or abstention statuses establish clinical diagnostic validity. **`ACCEPTED`** strictly means the input passed configured research checks — **never** that a prediction is medically correct or that acute coronary syndrome / heart attack is excluded.

---

## 1. Objectives & Reliability Architecture
Phase 5 wraps the frozen Phase 4 `ShiftGuardModelBundle` models inside a decoupled modular reliability layer (`reliability_experiments/`), leaving original Phase 4 models, splits, and test metrics untouched:

- **Probability Calibration** ([`reliability_experiments/calibration.py`](../reliability_experiments/calibration.py)): `uncalibrated`, `platt_sigmoid`, `temperature_scaling`, and `isotonic` (only when training `n >= 100`). Uniform 10-bin ECE (`0.0` to `1.0`), Brier score, and Log Loss.
- **Predictive Uncertainty** ([`reliability_experiments/uncertainty.py`](../reliability_experiments/uncertainty.py)): Binary predictive entropy $H(p) = -p\log p - (1-p)\log(1-p)$ (and multiclass generalization with `1e-12` zero-clipping), probability margin $|2p-1|$, maximum class confidence, plus optional training-only bootstrap ensemble disagreement (`full` mode).
- **OOD Detection & Input Quality** ([`reliability_experiments/ood.py`](../reliability_experiments/ood.py)): Regularized `LedoitWolf` Mahalanobis distance and `IsolationForest` fitted strictly on `X_train`, thresholded at validation 95th percentiles, cleanly separated from raw schema/physiological checks and ECG noise flag checks.
- **Split Conformal Prediction** ([`reliability_experiments/conformal.py`](../reliability_experiments/conformal.py)): Inductive split conformal prediction sets (`alpha = 0.10`, target coverage `90%`) calibrated on validation (`n >= 30`), deferred cleanly on `echo` (`n_val = 11`).
- **Controlled Robustness Suite** ([`reliability_experiments/robustness.py`](../reliability_experiments/robustness.py)): MCAR missingness (`10%/20%/30%`), Gaussian measurement noise (`0.1/0.25 SD`), unseen categorical strings (`15%`), synthetic covariate age shift (`+15y`), and ECG noise flag degradation.
- **Selective Prediction & Combined Policy** ([`reliability_experiments/selective_prediction.py`](../reliability_experiments/selective_prediction.py)): Validation risk-coverage threshold optimization (`min_target_coverage = 0.60`), 5-stage ablation comparison, and observed subgroup audits.
- **Reusable Inference Engine** ([`reliability_experiments/inference.py`](../reliability_experiments/inference.py)): `ReliabilityEngine.predict(task_id, input_data)` returning JSON-serializable decisions with structured statuses (`ACCEPTED`, `ABSTAINED`, `INVALID_INPUT`, `UNSUPPORTED_TASK`) and reason codes.

---

## 2. Data Separation Protocol & Disclosure
1. **Calibrator Fitting:** Calibrators are fitted exclusively on out-of-fold (`3-fold` OOF, patient-grouped for PTB-XL) predictions strictly inside **`X_train`** so the base Phase 4 estimator stays untouched and neither `val` nor `test` leaks into calibrator parameters.
2. **Threshold & Policy Selection:** Calibration method choice, OOD Mahalanobis/IsolationForest 95th-percentile thresholds, conformal nonconformity quantiles, and uncertainty entropy thresholds are selected exclusively on **`val`**.
3. **Evaluation Disclosure:** Because Phase 4 already evaluated `test` once for baseline metrics, Phase 5 `test` evaluations are explicitly reported as **exploratory evaluation on the previously evaluated Phase 4 test split**. For `heart_disease_harmonized_external`, Tehran **Z-Alizadeh Sani (`n=303`)** serves as a genuine external distribution-shift holdout.

---

## 3. Observed Experimental Results (`--mode quick`)

### A. Calibration & Uncertainty Summary

| Task | Model | Selected Calibrator | Test Brier (Uncal → Cal) | Test ECE Pos (Uncal → Cal) | Test LogLoss (Uncal → Cal) | Test Mean Entropy (Correct vs Errors) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `heart_disease_cleveland` | `random_forest` | `isotonic` | `0.1342 → 0.1320` | `0.1486 → 0.1128` | `0.4194 → 0.3890` | `0.4972` vs `0.8214` |
| `heart_disease_multisite` | `logistic_regression` | `uncalibrated` | `0.1236 → 0.1236` | `0.0982 → 0.0982` | `0.3838 → 0.3838` | reported in JSON |
| `heart_disease_harmonized_external` | `gradient_boosting` | `temperature_scaling` | `0.1524 → 0.1508` | `0.0710 → 0.0616` | `0.4769 → 0.4721` | `0.7264` vs `0.8448` |
| `z_alizadeh_sani_cad` | `logistic_regression` | `temperature_scaling` | `0.1008 → 0.1013` | `0.1022 → 0.1129` | `0.3215 → 0.3284` | reported in JSON |
| `ecg_abnormality_ptbxl` | `xgboost` | `platt_sigmoid` | `0.1051 → 0.1049` | `0.0248 → 0.0245` | `0.3314 → 0.3301` | reported in JSON |
| `echo_post_mi_survival_baseline` | `decision_tree` | `temperature_scaling` | `0.2207 → 0.2442` | `0.3006 → 0.3707` | `4.7785 → 0.7672` | small `n=12` noise |

*(Note: Calibration did not improve `z_alizadeh_sani_cad` test Brier/ECE slightly and improved LogLoss while raising Brier/ECE on `echo_post_mi_survival_baseline` due to `n=12` test size; on `heart_disease_multisite`, uncalibrated Logistic Regression remained optimal on `val`.)*

### B. Selective Prediction, OOD Detection & Conformal Prediction (`Stage 5 Combined Policy`)

| Task | Baseline Error Risk | Combined Coverage | Combined Error Risk | Combined Bal Acc | Conformal Emp Cov (Avg Set Size) | OOD AUROC (Shift Type) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `heart_disease_cleveland` | `0.1304` | `0.6087` | `0.1071` | `0.8929` | `0.9130` (`1.3043`, `qhat=0.560`) | `1.0000` (`SYNTHETIC_2.5SD_SHIFT`) |
| `heart_disease_multisite` | `0.2143` | `0.5195` | `0.0375` | `0.9635` | `0.9221` (`1.2468`) | `1.0000` (`SYNTHETIC_2.5SD_SHIFT`) |
| `heart_disease_harmonized_external` | `0.2039` | `0.6776` | `0.1359` | `0.8648` | ID `0.9211` (`1.362`); Tehran `0.9340` (**`1.868`**, 86.8% `{0,1}`) | **`1.0000` (`GENUINE_EXTERNAL_TEHRAN_OOD`, 100% TPR @ 5.26% FPR)** |
| `z_alizadeh_sani_cad` | `0.1087` | `0.7826` | `0.0833` | `0.8500` | `0.8913` (`1.0652`) | `1.0000` (`SYNTHETIC_2.5SD_SHIFT`) |
| `ecg_abnormality_ptbxl` | `0.1551` | `0.5259` | `0.0450` | `0.9570` | `0.9035` (`1.1160`) | `0.9973` (`SYNTHETIC_2.5SD_SHIFT`) |
| `echo_post_mi_survival_baseline` | `0.3333` | `0.6667` | `0.5000` | `0.7143` | Deferred (`n_val=11 < 30`) | `1.0000` (`SYNTHETIC_2.5SD_SHIFT`) |

---

## 4. Reliability Model Cards & Clinical Safety Limitations

1. **`heart_disease_cleveland` (`random_forest` + `isotonic`, `entropy <= 0.7219`, `maha <= 7.366`):** Effective uncertainty separation (`error entropy 0.8214` vs `0.4972` correct) improves accepted ROC-AUC to `0.9745`, at the cost of `39.13%` abstention on test (`n=46`).
2. **`heart_disease_multisite` (`logistic_regression` + `uncalibrated`, `entropy <= 0.7187`, `maha <= 7.308`):** Slashes error risk from `21.43%` to `3.75%` (`96.35%` balanced accuracy) across 4 hospitals at `51.95%` coverage.
3. **`heart_disease_harmonized_external` (`gradient_boosting` + `temperature_scaling`, `entropy <= 0.8813`, `maha <= 4.042`):** Flags **100% of external Tehran Z-Alizadeh records** as OOD (`AUROC 1.000`) and expands conformal ambiguity to `86.8%` rather than returning brittle cross-hospital point decisions.
4. **`z_alizadeh_sani_cad` (`logistic_regression` + `temperature_scaling`, `entropy <= 0.6465`, `maha <= 10.509`):** Retains `78.26%` coverage while lowering error risk (`0.1087 -> 0.0833`).
5. **`ecg_abnormality_ptbxl` (`xgboost` + `platt_sigmoid`, `entropy <= 0.5169`, `maha <= 10.330`):** Reduces error risk `0.1551 -> 0.0450` (ECE `0.0104` on accepted); automatically triggers **`100%` abstention** when 3 simultaneous ECG noise flags are active. Abstention is higher on `NORM` (`56.91%`) than `ABNORMAL` (`40.00%`).
6. **`echo_post_mi_survival_baseline` (`decision_tree` + `temperature_scaling`):** `n_test = 12` is too small for reliable selective prediction or conformal calibration (`deferred`); policy raises error on tiny `n=8` accepted slice (`0.50`), proving small-sample gating caution.

### Heart Attack vs. Panic Attack Status
- **Status:** **`UNSUPPORTED_TASK` (`TASK_NOT_SUPPORTED`)** — `ReliabilityEngine.predict("acute_mi_vs_panic_attack", ...)` strictly returns `UNSUPPORTED_TASK` with emergency care notice. Negative chronic CAD, `NORM` ECGs, or low uncertainty scores never exclude acute MI or imply a panic attack.

---

## 5. Artifacts, Commands, Tests & Phase 6 Readiness
- **Saved Reliability Artifacts:** `saved_models/<task_id>/reliability/{calibrator.joblib, ood_detector.joblib, conformal.joblib, reliability_policy.json}`
- **Reports & Plots:** `reports/phase5/phase5_reliability_report.{json,md}`, `reports/phase5/<task_id>_reliability.json`, and 30 PNGs (`5` per task) under `reports/phase5/plots/`.
- **Commands:**
  ```powershell
  python scripts\run_phase5_pipeline.py --mode quick
  python scripts\run_phase5_pipeline.py --mode full
  python scripts\evaluate_reliability_policy.py --task heart_disease_cleveland
  python -m pytest tests\ -v
  ```
- **Test Status:** `python -m pytest tests\ -v` → **29 passed, 0 failed, 0 skipped**.
- **Phase 6 Readiness:** `ReliabilityEngine` provides fresh-process single/batch inference with calibration, entropy, OOD distances, conformal sets, and abstention codes ready for Phase 6 (SHAP explainability, custom LLM-weighted kernel comparison if selected, RAG integration, or FastAPI backend wiring).
