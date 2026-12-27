# ShiftGuard Phase 3 — Data Quality & Preprocessing Report

> **Research Prototype Notice:** Preprocessing artifacts contain zero fitted test/validation statistics, preserve missingness explicitly, and exclude clinical identifiers from feature matrices.

## 1. Model-Ready Datasets Summary

| Dataset Bundle | Train | Val | Test | Features | Leakage Checks |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `ptbxl_ecg_structured` | 17414 | 2183 | 2198 | 160 | patient_id_overlap=0, ecg_id_overlap=0, missingness_threshold_fitted_on=train_only, preprocessor_fitted_on=train_only |
| `uci_echocardiogram_baseline` | 51 | 11 | 12 | 12 | echo_record_id_overlap=0, preprocessor_fitted_on=train_only |
| `uci_harmonized_cross_cohort` | 612 | 156 | 152 | 11 |  |
| `uci_heart_cleveland` | 212 | 45 | 46 | 29 | patient_uid_overlap=0, train_val_exact_overlap=0, train_test_exact_overlap=0, val_test_exact_overlap=0, preprocessor_fitted_on=train_only |
| `uci_heart_multisite` | 613 | 153 | 154 | 41 | patient_uid_overlap=0, train_val_exact_overlap=0, train_test_exact_overlap=0, val_test_exact_overlap=0, preprocessor_fitted_on=train_only |
| `z_alizadeh_sani_standalone` | 212 | 45 | 46 | 82 | patient_uid_overlap=0, train_val_exact_overlap=0, train_test_exact_overlap=0, val_test_exact_overlap=0, preprocessor_fitted_on=train_only |

## 2. Engineered Features Registry

| Group | Feature | Sources | Unit | Limitations |
| :--- | :--- | :--- | :--- | :--- |
| `uci_heart_disease` | `pct_predicted_max_hr` | thalach, age | ratio (fraction of predicted max HR) | Fox 220 - age formula is a population heuristic and beta-blocker use is unrecorded in UCI. |
| `uci_heart_disease` | `st_depression_hr_ratio` | oldpeak, thalach | mm / bpm | True ST/HR index uses exercise-induced change in heart rate rather than peak heart rate alone. |
| `uci_heart_disease` | `rate_pressure_proxy` | thalach, trestbps | bpm * mmHg | Uses resting systolic BP instead of peak exercise systolic BP, which is unavailable in UCI. |
| `z_alizadeh_sani` | `atherogenic_ldl_hdl_ratio` | LDL, HDL | ratio (mg/dL / mg/dL) | Sensitive to very low HDL denominators and fasting state. |
| `z_alizadeh_sani` | `tg_hdl_ratio` | TG, HDL | ratio (mg/dL / mg/dL) | Non-fasting triglyceride elevation inflates the ratio. |
| `z_alizadeh_sani` | `friedewald_non_hdl_chol` | LDL, TG | mg/dL (approx) | Friedewald VLDL approximation (TG/5) is inaccurate when TG > 400 mg/dL. |
| `z_alizadeh_sani` | `neutrophil_lymphocyte_ratio` | Neut, Lymph | ratio (% / %) | Non-specific; elevated by infection, stress, or corticosteroid therapy. |
| `z_alizadeh_sani` | `resting_shock_index` | PR, BP | bpm / mmHg | Reflects resting snapshot only; influenced by white-coat stress or rate-control drugs. |
| `ptbxl_unig_ecg` | `frontal_qrs_t_angle_deg` | QRS_AxisFront_Global, T_AxisFront_Global | degrees (0-180) | Depends on automated Uni-G axis estimation; planar projection omits sagittal/transverse spatial component. |
| `ptbxl_unig_ecg` | `st80_max_abs_mv` | ST_Amp80ms_I..ST_Amp80ms_V6 (12 leads) | mV | Automated Uni-G fiducial amplitude without raw waveform visual over-read cannot distinguish early repolarization from injury. |
| `ptbxl_unig_ecg` | `st80_max_elevation_mv` | ST_Amp80ms_I..ST_Amp80ms_V6 (12 leads) | mV | Not adjusted for lead-specific benign ST thresholds or QRS morphology (e.g., LBBB/pacing). |
| `ptbxl_unig_ecg` | `st80_min_depression_mv` | ST_Amp80ms_I..ST_Amp80ms_V6 (12 leads) | mV | Reciprocal depression and strain patterns cannot be distinguished without clinical context. |

## 3. Unsupported / Deferred Tasks
- **Heart Attack vs. Panic Attack Differentiation:** Disabled (`No accessible dataset contains paired clinically adjudicated acute MI and clinically established panic attack diagnoses with serial troponin.`). See `reports/phase3/heart_attack_vs_panic_feasibility.md`.
- **Stanford EchoNet-Dynamic:** Deferred (`Stanford AIMI Non-Commercial DUA required; imaging clips/CSVs not downloaded.`).

## 4. Generated Visualizations
- `reports/phase3/plots/uci_heart_multisite_missingness.png`
- `reports/phase3/plots/uci_heart_multisite_distributions.png`
- `reports/phase3/plots/z_alizadeh_sani_standalone_missingness.png`
- `reports/phase3/plots/z_alizadeh_sani_standalone_distributions.png`
- `reports/phase3/plots/ptbxl_ecg_structured_missingness.png`
- `reports/phase3/plots/ptbxl_ecg_structured_distributions.png`
- `reports/phase3/plots/uci_echocardiogram_baseline_missingness.png`
- `reports/phase3/plots/uci_echocardiogram_baseline_distributions.png`
- `reports/phase3/plots/ptbxl_ecg_structured_class_balance.png`
- `reports/phase3/plots/uci_echocardiogram_baseline_class_balance.png`
- `reports/phase3/plots/uci_heart_cleveland_class_balance.png`
- `reports/phase3/plots/uci_heart_multisite_class_balance.png`
- `reports/phase3/plots/z_alizadeh_sani_standalone_class_balance.png`
