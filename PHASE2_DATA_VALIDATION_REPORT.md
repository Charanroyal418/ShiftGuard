# ShiftGuard — Phase 2 Data Quality Validation & Compatibility Report

> **Verified Execution (`2026-12-30T15:33:48Z`):** Executed `python scripts\run_phase2_improvement.py --skip-download` (`Phase 2 validation passed: True`) and `python -m pytest tests\ -v` (**51/51 passed** in `82.89s`), alongside verified open-access downloads (`uci_heart_failure_519`, `uci_statlog_heart_145`, `physionet_ptbdb`) saved in [`data/documentation/dataset_manifest.json`](data/documentation/dataset_manifest.json) and [`data/documentation/phase2_validation_report.json`](data/documentation/phase2_validation_report.json).

---

## 1. Verified Phase 2 v2 Bundles (`data/processed/v2/`)

| Bundle | Splits (`Tr / Val / Te`, `Total`) | Class Balance (`1 / Total`) | Transformed Feat | Key Verified Improvements | Zero Leakage |
| :--- | :---: | :---: | ---: | :--- | :---: |
| `uci_heart_cleveland_v2` | `193 / 49 / 61` (`303`) | `46.1% / 44.9% / 45.9%` | `38` | Train-only Winsorization, unscaled binary missing flags, intake features | `0` overlap |
| `uci_heart_multisite_v2` | `587 / 147 / 184` (`918`) | `55.2% / 55.1% / 56.0%` | `39` | **`12`** negative `oldpeak` -> `NaN`, **`2`** duplicates removed, site missingness indicators dropped | `0` overlap |
| `uci_harmonized_cross_cohort_v2` | `587 / 147 / 184` (`918`) | `55.4% / 55.1% / 55.4%` | `12` | Fixed val/test class skew (`60.3% vs 50.7%` -> `55.1% vs 55.4%`), excluded mismatched `exang`, `6` aligned features | `0` overlap |
| `z_alizadeh_sani_v2` | `193 / 49 / 61` (`303`) | `71.0% / 71.4% / 72.1%` | `106` | `35` binary/categorical flags separated from `29` continuous scaled features | `0` overlap |
| `uci_echocardiogram_v2` | `47 / 12 / 15` (`74`) | `31.9% / 33.3% / 33.3%` | `18` | `6` follow-up leakage columns excluded + 3 baseline echo ratios | `0` overlap |
| `ptbxl_ecg_v2_audit` | `17,414` train rows | `56.4%` abnormal | `279` | Audited `all_finite_train: true`; `372` high-collinear pairs (`>= 0.94` on 5k sample) documented for Phase 3 pruning | `0` overlap |

---

## 2. Verified External & Cross-Dataset Compatibility Findings

- **UCI Statlog Heart (`ID 145`) vs. UCI Cleveland (`ID 45`) — `REJECT_POOLING_DUPLICATE_COHORT`:**
  - `statlog_rows: 270`, `cleveland_rows: 303`, **`exact_13_feature_overlap_rows: 270` (`100.0%` overlap)**. Pooling Statlog into Cleveland or Multisite would introduce exact duplicate patient leakage and is permanently blocked.
- **UCI Heart Failure Clinical Records (`ID 519`) — `cleaned_external_benchmark`:**
  - `rows: 299`, `duplicates: 0`, `missing_total: 0`, `death_event_positive: 96` (`32.1%`), `poolable_with_uci_echo: false` (HF labs/EF% + follow-up `time` vs post-MI M-mode echo). Stored cleanly in `data/external/heart_failure_clinical_records_cleaned.csv`.
- **PhysioNet PTB Diagnostic ECG (`v1.0.0`) — `downloaded_verified`:**
  - `RECORDS` (`10,980` bytes) and `CONTROLS` (`1,600` bytes) verified in `data/raw/physionet_ptbdb/`.
- **UCI 4-Site vs. Tehran Z-Alizadeh Sani & AMI vs. Panic:**
  - Tehran `Exertional CP = 0.0%` vs UCI `37.9%` mismatch resolved in `uci_harmonized_cross_cohort_v2` by excluding `exang`; `cross_dataset_pooling_allowed = False` enforced for `mimic_iv_ed_demo` (`222` stays) vs `impending_panic_symptoms` (`3,969` person-days).

---

## 3. Verified Pipeline & Test Results (`2026-12-30`)

- `python scripts\run_phase2_improvement.py`:
  - Supplementary downloads (`uci_heart_failure_519`, `uci_statlog_heart_145`, `physionet_ptbdb`): all `downloaded_verified` with SHA-256 hashes recorded.
  - Phase 2 v2 pipeline & validation: **`Phase 2 validation passed: True`**.
- `python -m pytest tests\ -v`:
  - **51 passed, 0 failed in `82.89s`** across all 11 test modules (including all 5 cases in [`tests/test_phase2_data_engineering.py`](tests/test_phase2_data_engineering.py) and all 3 cases in [`tests/test_ami_panic_pipeline.py`](tests/test_ami_panic_pipeline.py)).
- Existing `saved_models/*` and `datasets/processed/model_ready/*` remain **100% preserved** and verified by `test_phase4_training.py`, `test_phase5_reliability.py`, `test_phase6_explainability.py`, `test_phase7_backend_rag.py`, and `test_phase8_pdf_and_reliability_sync.py`.
