# ShiftGuard Phase 4 — Uncertainty Estimation Report

> **Important Note:** Low predicted uncertainty never proves a prediction is medically correct; borderline scores on familiar patterns differ fundamentally from unfamiliar out-of-distribution inputs.

---

## 1. Uncertainty Signals & Phase 4 Upgrades

Implemented and verified in [`reliability_experiments/uncertainty.py`](reliability_experiments/uncertainty.py), [`reliability_experiments/pipeline.py`](reliability_experiments/pipeline.py), and [`reliability_experiments/inference.py`](reliability_experiments/inference.py):

1. **Normalized Predictive Entropy (`entropy_norm`):** $H(p) / \ln 2 \in [0, 1]$ with safe epsilon clipping (`EPS = 1e-12`). Presented to users as **Uncertainty Level** (`Low < 0.35`, `Moderate < 0.70`, `High >= 0.70`), with full entropy metrics in Technical Details.
2. **Confidence Uncertainty & Margin:** `mean_confidence_uncertainty_all` (`1 - max(p, 1 - p)`) and `margin = |2p - 1|`.
3. **Zero-Retraining Native Ensemble Disagreement (`compute_native_ensemble_uncertainty`):** Extracts constituent tree/member probabilities from `RandomForestClassifier` (Cleveland, `150` trees) and `VotingClassifier` (`heart_disease_harmonized_external`, `z_alizadeh_sani_cad`, `3` members) at both evaluation and live online inference time without retraining.
4. **Uncertainty-vs-Error Discrimination (`error_uncertainty_auroc`, `error_uncertainty_spearman`):** Quantifies how cleanly `entropy_norm` separates misclassified held-out records from correct predictions.

---

## 2. Refreshed Uncertainty & Error-Detection Metrics Across All Six Tasks

From refreshed [`reports/phase5/*_reliability.json`](reports/phase5/phase5_reliability_report.json):

| Task ID | Validation Entropy Cutoff | `entropy_norm` (All / Correct / **Error**) | Confidence Unc (`1-maxP`) | Error-Detection AUROC | Error Spearman $\rho$ | Native Ensemble Disagreement (Members / Rate / Std) |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| `heart_disease_cleveland` | `0.928645` | `0.579* / — / 0.8728` | `0.2156` | **`0.7253`** | `0.2804` | `150` trees · rate `0.2422` · std `0.2634` |
| `heart_disease_multisite` | `0.718683` | `0.6484 / 0.5788 /` **`0.9034`** | `0.2077` | **`0.8718`** | **`0.5285`** | Single linear model (`N/A`) |
| `heart_disease_harmonized_external` | `0.764205` | `0.6924 / 0.6498 /` **`0.8400`** | `0.2257` | **`0.7374`** | `0.3458` | `3` members · rate `0.0373` · std `0.0399` |
| `z_alizadeh_sani_cad` | `0.539263` | `0.3500 / 0.2939 /` **`0.6628`** | `0.0961` | **`0.8315`** | **`0.4126`** | `3` members · rate `0.0290` · std `0.0761` |
| `ecg_abnormality_ptbxl` | `0.359520` | `0.3630 / 0.3097 /` **`0.7474`** | `0.1084` | **`0.8420`** | **`0.3883`** | Single XGBoost (`N/A`) |
| `echo_post_mi_survival_baseline` | `0.993204` | `— / — / —` (`n_test=12`) | — | `0.3438` | `-0.2635` | Single Decision Tree (`N/A`) |

*(Cleveland mean max prob `0.7844`, mean margin `0.5688`; Echo `n_test = 12` error AUROC `0.3438` reflects tiny-sample noise.)*

---

## 3. Key Findings

- **Strong Error Separation Across Validated Tasks:** Across all five sufficiently powered tasks (`Cleveland`, `Multisite`, `Harmonized`, `Z-Alizadeh`, `PTB-XL`), error-detection ROC-AUC ranges from **`0.7253` to `0.8718`** (`Spearman r = 0.2804` to `0.5285`), proving normalized calibrated entropy reliably concentrates on borderline/misclassified cases.
- **Native Ensemble Disagreement Added to Live API/UI:** Tree/voting member standard deviation and disagreement rate now surface automatically on live assessments for forest and ensemble tasks (`Cleveland`, `Harmonized`, `Z-Alizadeh`).
- **Validation-Only Thresholding Preserved:** Entropy cutoffs were chosen exclusively on validation risk-coverage curves subject to `coverage >= 0.60`.
