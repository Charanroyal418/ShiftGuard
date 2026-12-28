# ShiftGuard — Dataset Documentation & Provenance

All ShiftGuard cohorts are open-access public research datasets acquired with SHA-256 verification and strict train/validation/test isolation (`data_processing/`). **Zero synthetic records are used for training or validation.**

---

## 1. Supported Datasets & Model-Ready Splits

| Cohort / Task ID | Source | Raw Records | Model-Ready Splits (`Train / Val / Test`) | Transformed Features | Leakage Checks |
| :--- | :--- | ---: | :---: | ---: | :--- |
| `heart_disease_cleveland` | UCI Heart Disease ID 45 (Cleveland) | 303 | `212 / 45 / 46` | 29 | Duplicate-signature grouped stratified split; `0` overlap |
| `heart_disease_multisite` | UCI ID 45 (Cleveland, Hungarian, Switzerland, VA Long Beach) | 920 (`303 + 294 + 123 + 200`) | `613 / 153 / 154` | 41 | Site-stratified duplicate-grouped split; `0` overlap |
| `heart_disease_harmonized_external` | UCI ID 45 (`n=920`) -> External Tehran (`n=303`) | 920 + 303 external | `612 / 156 / 152` + `303` ext | 11 | External Tehran cohort transformed out-of-sample without refitting |
| `z_alizadeh_sani_cad` | UCI Z-Alizadeh Sani ID 412 (Tehran) | 303 (56 raw cols) | `212 / 45 / 46` | 82 | Normalized string spelling (`Fmale -> Female`), train-only imputer/scaler |
| `ecg_abnormality_ptbxl` | PhysioNet PTB-XL v1.0.3 + PTB-XL+ v1.0.1 | 21,799 DB / 21,795 matched Uni-G (`18,868` unique patients) | `17,414 / 2,183 / 2,198` | 279 *(expanded from 160)* | Official `strat_fold` (1–8 train / 9 val / 10 test); `patient_id_overlap = 0`, `ecg_id_overlap = 0` |
| `echo_post_mi_survival_baseline` | UCI Echocardiogram ID 38 | 131 parsed (`line 50` malformed quarantined; 74 labeled) | `51 / 11 / 12` | 12 | Follow-up outcome leakage columns excluded; exploratory low-sample flag |

---

## 2. Unsupported, Blocked & Deferred Datasets

- **`acute_mi_vs_panic_attack` (`blocked_clinical_data_required`):** Intentionally blocked. No open-access dataset pairs clinician-adjudicated acute myocardial infarction (AMI) with clinician-established panic attack diagnoses and serial troponin assays. ShiftGuard never relabels negative chronic CAD rows as panic attacks.
- **`echonet_dynamic_lvef` (`deferred`):** Deferred pending Stanford AIMI Non-Commercial Data Use Agreement approval for echocardiogram videos.
- **`mendeley_erbil_heart_attack` & `physionet_mimic_iv_ed`:** Access-gated / unauthorized for anonymous automated download (`HTTP 401` / PhysioNet credentialed approval required).

---

## 3. Clinical Data Quality & Feature Engineering Rules

1. **Sentinel Zeros Preserved as Missing (`uci_heart_disease`):** Physiologically impossible zeros in `chol` and `trestbps` are flagged (`chol_was_zero_flag`, `trestbps_was_zero_flag`) and converted to `NaN` prior to train-only median imputation (`cleaning.py`).
2. **ECG Quality Flags & 12-Lead Measurements (`ecg_preprocessing.py`, `feature_engineering.py`):** Preserves PTB-XL noise/drift/pacing annotations (`flag_baseline_drift`, `flag_static_noise`, `flag_burst_noise`, `flag_electrodes_problems`, `flag_pacemaker`) and expanded 12-lead amplitudes (`P_Amp`, `Q_Amp`, `R_Amp`, `S_Amp`, `ST_Slope`, `ST_Amp80ms`, `T_Amp`, `QRS_Dur`, `QT_Int`), frontal QRS-T angle, Sokolow-Lyon/Cornell LVH indices, and precordial R progression.
3. **Train-Only Preprocessing:** All `ColumnTransformer` median/most-frequent imputers, `StandardScaler` / `RobustScaler`, `OneHotEncoder`, and `CollinearAndArtifactPruner` fit exclusively on training splits.
