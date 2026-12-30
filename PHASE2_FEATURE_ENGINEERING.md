# ShiftGuard — Phase 2 Clinical Feature Engineering Documentation

> **Prediction-Time Constraint:** Every engineered feature in both `data_processing/feature_engineering.py` (Phase 3 baseline) and `data_processing/phase2_pipeline.py` (Phase 2 v2) uses **only** baseline intake/ECG/echo variables available at prediction time. Follow-up survival months (`survival_months`, `still_alive`, `time`) and discharge diagnoses are strictly excluded.

---

## 1. UCI Cleveland & UCI Multisite (`UCIPhase2FeatureEngineer`)

| Feature | Formula | Unit / Type | Clinical Rationale | Phase |
| :--- | :--- | :--- | :--- | :---: |
| `pct_predicted_max_hr` | `thalach / (220 - age)` | ratio | Chronotropic reserve during stress testing; chronotropic incompetence tracks ischemia | Phase 3 |
| `st_depression_hr_ratio` | `oldpeak / thalach` | mm / bpm | Heart-rate-normalized ST depression severity | Phase 3 |
| `rate_pressure_proxy` | `thalach * trestbps` | bpm·mmHg | Proxy myocardial oxygen demand product | Phase 3 |
| `chronotropic_reserve_deficit` | `max(0, (220 - age) - thalach)` | bpm deficit | Quantifies degree of blunted peak heart-rate response without clipping excess response | **Phase 2 v2** |
| `age_trestbps_load` | `(age * trestbps) / 100` | age·mmHg Proxy | Cumulative vascular age-pressure interaction | **Phase 2 v2** |
| `ischemic_burden_proxy` | `oldpeak * (1 + exang)` | weighted mm | Amplifies ST depression severity when accompanied by stress-induced angina | **Phase 2 v2** |
| `hypertensive_bp_flag` | `trestbps >= 140` (`NaN` if missing) | binary categorical | Standard clinical Stage-2 systolic hypertension threshold indicator | **Phase 2 v2** |

---

## 2. Z-Alizadeh Sani CAD (`ZAlizadehPhase2FeatureEngineer`)

| Feature | Formula | Unit / Type | Clinical Rationale | Phase |
| :--- | :--- | :--- | :--- | :---: |
| `atherogenic_ldl_hdl_ratio` | `LDL / HDL` | ratio | Classic atherogenic lipid imbalance marker | Phase 3 |
| `tg_hdl_ratio` | `TG / HDL` | ratio | Surrogate for insulin resistance and small dense LDL | Phase 3 |
| `friedewald_non_hdl_chol` | `LDL + TG / 5` | mg/dL | Estimated non-HDL cholesterol when total cholesterol is absent | Phase 3 |
| `neutrophil_lymphocyte_ratio` | `Neut / Lymph` | ratio | Systemic inflammatory marker associated with CAD severity | Phase 3 |
| `resting_shock_index` | `PR / BP` | bpm / mmHg | Resting hemodynamic stress index | Phase 3 |
| `rate_pressure_product` | `BP * PR` | mmHg·bpm | Baseline myocardial oxygen demand index (`PR` and `BP` both at rest) | **Phase 2 v2** |
| `bmi_derived_check` | `Weight / (Length / 100)^2` | kg/m² | Cross-checks anthropometric consistency against recorded `BMI` | **Phase 2 v2** |
| `hypertensive_bp_flag` | `BP >= 140` | binary categorical | Resting systolic hypertension flag | **Phase 2 v2** |
| `ischemic_ecg_sign_count` | `Q Wave + St Elevation + St Depression + Tinversion` | count (`0–4`) | Aggregates cumulative resting 12-lead ECG ischemic abnormalities without inflating `p` | **Phase 2 v2** |

*(Plus categorical separation of binary clinical flags instead of standardization via `StandardScaler`, lowering continuous noise on `n_train = 212`.)*

---

## 3. PTB-XL Structured ECG (`PTBXLPhase2FeatureEngineer`)

| Feature | Formula | Unit / Type | Clinical Rationale | Phase |
| :--- | :--- | :--- | :--- | :---: |
| `frontal_qrs_t_angle_deg` | `min(\|QRS_Axis - T_Axis\| % 360, 360 - ...)` | deg (`0–180`) | Repolarization spatial discordance marker | Phase 3 |
| `st80_max_abs_mv` | `max(\|ST_Amp80ms\|)` across 12 leads | mV | Peak absolute J+80ms ST deviation | Phase 3 |
| `st80_max_elevation_mv` / `st80_min_depression_mv` | `max` / `min` `ST_Amp80ms` across 12 leads | mV | Separates acute injury elevation vs ischemic depression directions | Phase 3 |
| `sokolow_lyon_lvh_mv` / `cornell_lvh_mv` | `\|S_V1\| + max(\|R_V5\|,\|R_V6\|)` / `\|R_aVL\| + \|S_V3\|` | mV | Standard clinical ECG hypertrophy voltage criteria (`HYP`) | Phase 3 |
| `precordial_r_progression_diff` | `R_V4 - R_V1` | mV | Anterior R-wave progression index | Phase 3 |
| `t_inversion_lead_count` / `pathological_q_min_mv` / `qtc_method_spread_ms` | Count `T < -0.10` / min `Q_Amp` / QTc range | count / mV / ms | Multi-lead ischemia & repolarization formula divergence | Phase 3 |
| `st80_dispersion_mv` | `std(ST_Amp80ms_I..V6)` | mV | Cross-lead ST dispersion quantifying regional vs global shift | **Phase 2 v2** |
| `st80_elevated_lead_count` | Count `ST_Amp80ms > 0.10 mV` across 12 leads | count (`0–12`) | Contiguous/multi-lead ST elevation burden | **Phase 2 v2** |
| `st80_depressed_lead_count` | Count `ST_Amp80ms < -0.05 mV` across 12 leads | count (`0–12`) | Multi-lead ST depression burden | **Phase 2 v2** |
| `pr_to_qrs_ratio` | `PR_Int_Global / QRS_Dur_Global` | ratio | AV conduction vs intraventricular depolarization balance | **Phase 2 v2** |

---

## 4. UCI Echocardiogram (`EchoPhase2FeatureEngineer`)

| Feature | Formula | Unit / Type | Clinical Rationale | Phase |
| :--- | :--- | :--- | :--- | :---: |
| `contractile_reserve_ratio` | `fractional_shortening / wall_motion_index` | ratio | Combines global LV shortening with regional wall-motion severity (`wmi > 0` guard) | **Phase 2 v2** |
| `ventricular_dilation_severity` | `lvdd * wall_motion_index` | cm·index | Composite post-MI ventricular dilation and dyskinesis burden | **Phase 2 v2** |
| `elderly_mi_risk_interaction` | `age_at_heart_attack * wall_motion_index` | yr·index | Captures prognostic vulnerability of wall-motion dysfunction in older post-MI patients | **Phase 2 v2** |
