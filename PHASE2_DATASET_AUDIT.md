# ShiftGuard — Phase 2 Detailed Dataset Quality Audit Report

> **Audit Basis:** All counts, missingness rates, duplicate flags, invalid-value counts, and target balances below come verbatim from `datasets/metadata/validation_summary.json`, `datasets/metadata/preparation_summary.json`, `datasets/processed/model_ready/*/split_metadata.json`, `reports/phase3/phase3_data_quality_report.{md,json}`, and `data/ami_vs_panic/validation/analysis_summary.json`.

---

## 1. Comprehensive Profile of Existing 6 Datasets (+ AMI vs. Panic Cohorts)

| Dataset | Source & Licence | Total Records | Raw / Transformed Feat | Target Class Balance | Missing Values (Key Findings) | Exact Duplicates | Invalid / Outlier Flags |
| :--- | :--- | ---: | :---: | :--- | :--- | ---: | :--- |
| **UCI Cleveland** (`heart_disease_cleveland`) | UCI ID 45 (`CC BY 4.0`) | **303** (`212/45/46`) | `13` / `29` | `1: 139` (`45.87%`), `0: 164` (`54.13%`) | `ca: 4 (1.32%)`, `thal: 2 (0.66%)` | `0` | `0` impossible zeros; numeric `0` missing indicators in train |
| **UCI Multisite (4 Hospitals)** (`heart_disease_multisite`) | UCI ID 45 (`CC BY 4.0`) | **920** (`613/153/154`) | `13` / `41` | `1: 509` (`55.33%`), `0: 411` (`44.67%`) | Post zero->NaN: `ca: 66.4%`, `thal: 52.8%`, `slope: 33.6%`, `chol: 21.96%` (`123/123` Switzerland!), `trestbps: 6.52%`, `oldpeak: 6.74%` | **2** (`1` Hungarian, `1` VA Long Beach) | **`172`** `chol==0`, **`1`** `trestbps==0`, **`12`** negative `oldpeak < 0` (`11` Switz, `1` VA) |
| **Harmonized Cross-Cohort** (`heart_disease_harmonized_external`) | UCI ID 45 -> Tehran ID 412 (`CC BY 4.0`) | **920** (`612/156/152`) + **303** ext | `5` / `11` | UCI Train `55.23%` pos; Val **`60.26%`** vs Test **`50.66%`**; Tehran **`71.29%`** (`216/303`) | UCI `trestbps: 6.52%`, `fbs: 9.78%`, `exang: 5.98%`; Tehran `0%` missing | `2` in UCI source | Tehran `Exertional CP` is **`0.0%` positive** vs UCI `exang` `37.9%` (`KS=0.449`) |
| **PTB-XL ECG + Uni-G** (`ecg_abnormality_ptbxl`) | PhysioNet v1.0.3 + v1.0.1 (`CC BY 4.0`) | **21,799** DB / **21,795** matched (`18,868` patients) | `150` / `279` | Train `56.38%` abn, Val `56.25%`, Test `56.19%` | `height: 68.01%`, `weight: 56.78%` (dropped); `heart_axis: 38.85%`; quality cols `85–99.8%` null mapped to `0/1` | `0` (`max 10` ECGs/patient) | `PR` out of `50–500 ms`: **`23`**; `QRS` out of `30–300 ms`: **`5`**; `617` correlated pairs (`>=0.94`) |
| **Z-Alizadeh Sani CAD** (`z_alizadeh_sani_cad`) | UCI ID 412 Tehran (`CC BY 4.0`) | **303** (`212/45/46`) | `55` / `82` | `Cad: 216` (**`71.29%`**), `Normal: 87` (`28.71%`) | `0` missing across all 56 raw columns | `0` | `"Fmale"` typo in `Sex`; `0/1` flags treated as continuous floats; `20` collinear pairs |
| **UCI Echocardiogram** (`echo_post_mi_survival_baseline`) | UCI ID 38 (`CC BY 4.0`) | **132** raw lines -> **131** parsed -> **74** labeled (`51/11/12`) | `7` / `12` | `alive_at_1`: `0: 50` (`67.57%`), `1: 24` (`32.43%`), **`MISSING: 57` (`43.51%`)** | `alive_at_1: 43.5%`, `epss: 10.69%`, `lvdd: 7.63%`, `fs: 5.34%`, `age: 3.82%` | `0` | Line `50` malformed (`14` fields instead of `13`, quarantined); tiny `n=74` |
| **MIMIC-IV-ED Demo v2.2** (`ami_vs_panic`) | PhysioNet (`ODbL-1.0`) | **222** stays (`64` unique patients) | ED relational | **2** AMI (`I214`), **0** strict panic (`F410`), **1** anxiety (`F419`) | `pain_numeric: 18.0%`, `temperature: 12.2%`, `hr/o2sat/dbp: 10.8%` | `0` stays removed | `temperature` out-of-bounds: `1`, `dbp` out-of-bounds: `1` |
| **Impending Panic Symptoms** (`ami_vs_panic`) | Zenodo `14184111` (`CC BY 4.0`) | **3,969** person-days (`43` patients) | `71` features | **254** Day-Before-Panic (`DBP`) events | `0.0%` missing in `merged_df.feather` | `0` | Longitudinal outpatient days (no acute ED MI) |

---

## 2. Root Data Quality Issues Discovered in Phase 1/2 Audit

1. **Unfixed Negative `oldpeak` (`12` UCI Records):** `validation_summary.json` flagged `11` Switzerland and `1` VA Long Beach records with `oldpeak < 0.0`, yet `data_processing/cleaning.py` never converted them to `NaN` or flagged them.
2. **Site-Driven Missingness Confounding (`UCI Multisite`):** Switzerland has `100%` missing `chol` (`123/123` zero sentinels) and `95.9%` missing `ca`; Hungary/VA have `99%` missing `ca`. Passing `SimpleImputer(add_indicator=True)` through `StandardScaler` creates continuous floating-point site indicators (`num__missingindicator_*`) that models exploit over physiology.
3. **Unstratified Inner Group Split (`pipeline_utils.py`):** `uci_harmonized_cross_cohort` ended up with **`60.26%`** positive prevalence in `val` vs **`50.66%`** in `test` (`9.6 pp` skew) because `GroupShuffleSplit` was unstratified, and its `split_metadata.json` omitted `class_balance` & `leakage_checks`.
4. **Silent `NaN -> 0` Coercion (`cleaning.py:124`):** `np.where(pd.to_numeric(df["FBS"], ...) > 120, 1, 0)` maps `NaN` to `0` if missing values occur in `FBS`.
5. **Typed vs Binary Misclassification (`Z-Alizadeh Sani`):** Binary `0/1` clinical signs (`DM`, `HTN`, `Q Wave`, `St Elevation`, etc.) were passed into `StandardScaler` alongside continuous blood labs on only `212` training rows (`82` transformed features -> high dimensionality).
6. **Stale Phase 3 Reports (`reports/phase3/`):** Still list `160` PTB-XL features and `4` engineered features instead of the active `279` features on disk.
