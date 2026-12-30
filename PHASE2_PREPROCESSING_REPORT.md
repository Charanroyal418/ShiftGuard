# ShiftGuard — Phase 2 Data Cleaning & Preprocessing Report

> **Architecture Separation:** Existing frozen splits in `datasets/processed/model_ready/` and trained bundles in `saved_models/` remain **100% unmodified**. All Phase 2 preprocessing improvements output into isolated `data/processed/v2/` bundles via [`data_processing/phase2_pipeline.py`](data_processing/phase2_pipeline.py) and [`scripts/run_phase2_improvement.py`](scripts/run_phase2_improvement.py).

---

## 1. Specific Preprocessing Improvements Over Phase 3 (`v1 -> v2`)

| Improvement | Previous Behavior (`Phase 3 v1`) | Improved Behavior (`Phase 2 v2`) | Target Dataset(s) |
| :--- | :--- | :--- | :--- |
| **Negative `oldpeak` sanitization** | `12` records with `oldpeak < 0.0` (`11` Switzerland, `1` VA) left as raw negative numbers | Flagged in `oldpeak_was_negative_flag` and converted cleanly to `NaN` prior to train-only imputation | `uci_heart_multisite_v2`, `uci_heart_cleveland_v2` |
| **Exact duplicate row removal** | `2` duplicate feature rows (`1` Hungarian, `1` VA) kept in Multisite dataset (`920` rows) | Removed deduplicated exact feature rows (`920 -> 918`) **before** grouped splitting | `uci_heart_multisite_v2`, `uci_harmonized_cross_cohort_v2` |
| **Unscaled binary `0/1` missing flags** | `SimpleImputer(add_indicator=True)` indicators passed through `StandardScaler`, creating arbitrary floats (`-0.2917`) | Separated `FeatureUnion(scaled_numeric, MissingIndicator)` so missing flags stay exact `0.0 / 1.0`; added zero-missingness-indicator option for Multisite to stop hospital-ordering leakage | `uci_heart_cleveland_v2`, `uci_heart_multisite_v2`, `uci_echocardiogram_v2` |
| **Train-only percentile Winsorization** | Extreme non-zero lab/vital tails unclipped during linear scaling | Added `TrainOnlyPercentileClipper(0.005, 0.995)` fitted strictly on `X_train` to bound extreme tails without dropping valid patients | All v2 tabular pipelines |
| **Stratified grouped splitting fix** | Inner `GroupShuffleSplit` was unstratified (`uci_harmonized` val `60.3%` vs test `50.7%` pos) | Replaced with two-stage `StratifiedGroupKFold` (`split_stratified_grouped_v2`) preserving class balance AND zero group overlap across all splits | All v2 bundles |
| **Harmonized schema semantic fix** | Included `exang` (`0.0%` positive in Tehran vs `37.9%` in UCI), causing `46.3%` external sensitivity | Built clean 6-feature non-invasive view (`age, sex, trestbps, fbs_gt_120, typical_chest_pain, resting_ecg_abnormal`) excluding `exang` | `uci_harmonized_cross_cohort_v2` |
| **Binary vs continuous separation** | Binary `0/1` indicators (`DM`, `HTN`, `Q Wave`, `St Elevation`, etc.) standardized via `StandardScaler` | Routed all `nunique <= 2` flags + ordinal scores (`Function Class`, `Region RWMA`) to categorical encoding cleanly | `z_alizadeh_sani_v2` |

---

## 2. Leakage-Free Preprocessing Sequence

1. **Train/Val/Test Isolation First:** Grouping signatures (`_sig`) and patient IDs (`patient_uid`, `patient_id`) split via `StratifiedGroupKFold` (or official PTB-XL `strat_fold` `1-8 / 9 / 10`) **before** any statistics are computed.
2. **Train-Only Fitting:** `SimpleImputer(strategy="median")`, `TrainOnlyPercentileClipper`, `StandardScaler`, `MissingIndicator`, and `OneHotEncoder(handle_unknown="ignore")` fit **strictly** on `X_train` and transform `X_val`, `X_test`, and `X_external` out-of-sample.
3. **No Fabrication of Missing Values:** Missing clinical measures are preserved as `NaN` through preparation/auditing (`data/processed/*.csv`) and only median-imputed + flagged inside the serialized `preprocessor.joblib` pipeline fitted on training data.
4. **Heart Failure External Isolation:** `UCI Heart Failure Clinical Records (ID 519)` is cleaned independently into `data/external/heart_failure_clinical_records_cleaned.csv` with explicit documentation warning against `time` (follow-up duration) target leakage if treated as an intake-only predictor.
