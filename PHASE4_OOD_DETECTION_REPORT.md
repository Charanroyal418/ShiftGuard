# ShiftGuard Phase 4 — Out-of-Distribution (OOD) Detection Report

> **User-Facing Naming:** OOD Detection is presented to non-technical users as **Unusual Input Check**, while Ledoit-Wolf Mahalanobis Distance and Isolation Forest anomaly thresholds remain inspectable in Technical Details.

---

## 1. OOD Architecture & Phase 4 Upgrades

Implemented and verified in [`reliability_experiments/ood.py`](reliability_experiments/ood.py) and [`reliability_experiments/pipeline.py`](reliability_experiments/pipeline.py):

1. **Train-Fit / Validation-Calibrated Dual Detectors:**
   - **Ledoit-Wolf Shrinkage Mahalanobis Distance:** Regularized precision matrix fitted exclusively on `X_train`; threshold calibrated strictly at the validation **95th percentile**.
   - **Isolation Forest:** `150`-tree anomaly detector fitted on `X_train`; anomaly score `-score_samples(X)` calibrated strictly at the validation **95th percentile**.
2. **Phase 4 Improvements Implemented & Verified:**
   - **Severe Shift Safety Override (`is_ood_severe_mahalanobis`):** `is_ood_combined = (is_ood_maha & is_ood_iso) | (maha_dist > 1.5 * mahalanobis_threshold)` so extreme covariate outliers cannot bypass OOD abstention if only Mahalanobis spikes.
   - **Full Benchmark Logging (`Mahalanobis`, `Isolation Forest`, `Combined Gate`):** Reports AUROC, AP, ID FPR, ID TNR, OOD TPR, and **OOD FNR (`1 - TPR`)** for every detector.
   - **Validation Threshold Bootstrap Stability (`assess_ood_threshold_stability`):** Quantifies 200-bootstrap mean, std, and 95% interval strictly on `X_val` (zero test leakage).
   - **Expanded Physiological Impossibility Bounds (Multi-Unit Safe):** Validates `age`/`Age`/`age_at_heart_attack` (`10–120`), `trestbps`/`BP` (`20–320`), `chol` (`10–1200`), `thalach`/`PR` (`20–260`), `oldpeak` (`-3–15`), `BMI` (`8–100`), `EF-TTE` (`1–95`), `epss` (`0–80`), `lvdd` (`0.5–20`), `HR__Global` (`15–320`), `HB` (`1–25`), and `WBC` (`0.1–500000`, supporting both `10³/µL` and `cells/mm³`).

---

## 2. Refreshed OOD Benchmarks & Validation Threshold Stability

From refreshed [`reports/phase5/*_reliability.json`](reports/phase5/phase5_reliability_report.json):

| Task ID | Maha Val Thr (`Boot Std`, `95% CI`) | IF Val Thr (`Boot Std`) | Benchmark (`+2.5 SD` / External) | Maha AUROC (ID FPR / FNR) | IF AUROC (ID FPR / FNR) | Combined Gate AUROC (ID FPR / FNR) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `heart_disease_cleveland` | `7.3658` (`1.321`, `[6.03, 10.83]`) | `0.5829` (`0.015`) | Synth `+2.5 SD` (`n=46`) | `1.000` (`0.044 / 0.000`) | `1.000` (`0.109 / 0.000`) | **`1.000`** (`0.000 / 0.000`) |
| `heart_disease_multisite` | `7.3084` (`0.627`, `[6.51, 8.76]`) | `0.5628` (`0.009`) | Synth `+2.5 SD` (`n=154`) | `1.000` (`0.046 / 0.000`) | `1.000` (`0.084 / 0.000`) | **`1.000`** (`0.026 / 0.000`) |
| `heart_disease_harmonized_external` | `4.0424` (`0.075`, `[3.93, 4.29]`) | `0.6286` (`0.010`) | Synth `+2.5 SD` (`n=152`) | `1.000` (`0.053 / 0.000`) | `0.996` (`0.046 / 0.020`) | **`1.000`** (`0.040 / 0.000`) |
| `heart_disease_harmonized_external` | `4.0424` (`0.075`, `[3.93, 4.29]`) | `0.6286` (`0.010`) | **Genuine Tehran (`n=303`)** | `0.5823` (`0.053 / 0.974`) | **`0.6009`** (`0.046 / 0.861`) | `0.5917` (`0.040 / 0.987`) |
| `z_alizadeh_sani_cad` | `10.5094` (`0.558`, `[9.52, 11.62]`) | `0.5229` (`0.019`) | Synth `+2.5 SD` (`n=46`) | `1.000` (`0.065 / 0.000`) | `1.000` (`0.000 / 0.000`) | **`1.000`** (`0.000 / 0.000`) |
| `ecg_abnormality_ptbxl` | `13.5239` (`0.391`, `[12.79, 14.33]`) | `0.5018` (`0.006`) | Synth `+2.5 SD` (`n=2,198`) | `0.9973` (`0.052 / 0.000`) | **`0.9982`** (`0.050 / 0.000`) | **`0.9973`** (`0.039 / 0.000`) |
| `echo_post_mi_survival_baseline` | `3.7302` (`0.333`, `[2.96, 3.98]`) | `0.5393` (`0.014`) | Synth `+2.5 SD` (`n=12`) | `1.000` (`0.250 / 0.000`) | `1.000` (`0.083 / 0.000`) | **`1.000`** (`0.083 / 0.000`) |

---

## 3. Key Findings & Limitations

- **Combined Gate Cuts In-Distribution False Alarms:** Pairing Mahalanobis + Isolation Forest lowered ID false positive rate across **all 6 tasks** vs standalone Mahalanobis (e.g. PTB-XL `0.0523 → 0.0391`, Cleveland `0.0435 → 0.0000`, Multisite `0.0455 → 0.0260`, Echo `0.2500 → 0.0833`) while maintaining **`100%` TPR (`FNR = 0.0`)** on `+2.5 SD` covariate shift.
- **Unlabelled Concept/Coding Shift Limitation (`Tehran`):** Isolation Forest slightly outperformed Mahalanobis on Tehran (`AUROC 0.6009`, TPR `13.86%` vs `2.64%`), yet unsupervised covariate detectors still miss `86%–99%` of Tehran patients because age/BP/sex largely overlap UCI while symptom definitions (`Exertional CP = 0%`) and prevalence (`71.3%`) shifted silently.
- **Unit Awareness Lesson Learned:** Early Phase 4 testing of narrow `WBC <= 500` bounds flagged all Z-Alizadeh Sani `cells/mm³` rows as `INVALID_INPUT`, which was caught immediately and resolved to `(0.1, 500000.0)` with regression coverage in [`test_phase4_reliability_xai.py`](tests/test_phase4_reliability_xai.py).
