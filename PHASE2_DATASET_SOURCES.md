# ShiftGuard — Phase 2 Dataset Sources, Licenses & Access Status

> **Reproducible Manifest:** Structured metadata for all sources is saved in [`data/documentation/DATASET_MANIFEST.md`](data/documentation/DATASET_MANIFEST.md) and written programmatically to [`data/documentation/dataset_manifest.json`](data/documentation/) by `data_processing/phase2_downloader.py`.

---

## 1. Existing Primary Datasets (Preserved in `datasets/raw/`)

| Dataset | Platform & Official URL | Licence | Access | Sample Count | Intended ShiftGuard Task |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UCI Heart Disease (ID 45)** | [UCI Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) | CC BY 4.0 | Open | 303 Cleveland / 920 4-site | `heart_disease_cleveland`, `heart_disease_multisite`, `heart_disease_harmonized_external` |
| **UCI Z-Alizadeh Sani (ID 412)** | [UCI Repository](https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani) | CC BY 4.0 | Open | 303 patients | `z_alizadeh_sani_cad` & Tehran external validation |
| **PhysioNet PTB-XL v1.0.3 + PTB-XL+ v1.0.1** | [PhysioNet](https://physionet.org/content/ptb-xl-plus/1.0.1/) | CC BY 4.0 | Open | 21,799 DB / 21,795 Uni-G | `ecg_abnormality_ptbxl` |
| **UCI Echocardiogram (ID 38)** | [UCI Repository](https://archive.ics.uci.edu/dataset/38/echocardiogram) | CC BY 4.0 | Open | 131 parsed (74 labeled) | `echo_post_mi_survival_baseline` |

---

## 2. Additional Open Datasets Identified & Integrated Under `data/`

### A. Supplementary & Overlap-Audit Cardiac/ECG Datasets (`data/raw/`, `data/external/`)
1. **UCI Heart Failure Clinical Records (ID 519)**
   - **URL:** https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records
   - **Download URL:** `https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip`
   - **Licence:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
   - **Profile:** `299` heart-failure patients, `13` attributes (`age`, `anaemia`, `creatinine_phosphokinase`, `diabetes`, `ejection_fraction`, `high_blood_pressure`, `platelets`, `serum_creatinine`, `serum_sodium`, `sex`, `smoking`, `time`, target `DEATH_EVENT`).
   - **Role:** External clinical heart-failure survival benchmark (`data/external/`). **Kept separate** from `uci_echocardiogram` (`DEATH_EVENT` with follow-up `time` and EF% != post-MI M-mode echo).
2. **UCI Statlog (Heart) Dataset (ID 145)**
   - **URL:** https://archive.ics.uci.edu/dataset/145/statlog+heart
   - **Download URL:** `https://archive.ics.uci.edu/static/public/145/statlog+heart.zip`
   - **Licence:** `CC BY 4.0`
   - **Profile:** `270` rows, `13` attributes (`heart.dat`).
   - **Role:** **Overlap Audit Only** — verified literature proves Statlog Heart is a 270-row subset of **UCI Cleveland (ID 45)**; `audit_statlog_cleveland_overlap()` blocks merging it into Cleveland/Multisite training to prevent exact duplicate train/test leakage.
3. **PhysioNet PTB Diagnostic ECG Database (v1.0.0 Index & Headers)**
   - **URL:** https://physionet.org/content/ptbdb/1.0.0/
   - **Licence:** Open Data Commons Attribution License (`ODC-BY 1.0`)
   - **Profile:** `549` 15-lead (`1000 Hz`) records from `290` subjects (`MI`, `cardiomyopathy`, `healthy controls`). Indexed via `RECORDS` and `CONTROLS` into `data/raw/physionet_ptbdb/`.
4. **Chapman-Shaoxing 12-Lead ECG Database (PhysioNet, Documented Candidate)**
   - **URL:** https://physionet.org/content/ecg-arrhythmia/1.0.0/
   - **Licence:** `CC BY 4.0` (`10,646` patients / `45,152` 500 Hz 10-second records with rhythm & diagnostic labels). Identified for future multi-cohort external ECG validation once waveform storage/RAM permits.

### B. AMI vs. Panic Attack Research Cohorts (`data/ami_vs_panic/`)
- **MIMIC-IV-ED Demo v2.2** (`physionet.org/content/mimic-iv-ed-demo/2.2/`, `ODbL-1.0`): Downloaded & SHA-256 verified (`222` stays, `64` patients; `2` AMI, `0` strict panic).
- **Impending Panic Symptoms** (`doi.org/10.5281/zenodo.14184111`, `CC BY 4.0`): Downloaded curated tables (`3,969` person-days, `43` participants, `254` DBP events; `0` acute MI).

---

## 3. Restricted / Credentialed Sources (Manual User Action Required)

| Dataset | Licence & Restriction | Manual Access Steps |
| :--- | :--- | :--- |
| **PhysioNet MIMIC-IV-ED v2.2 & MC-MED** | PhysioNet Credentialed Health Data License 1.5.0 | Register on `physionet.org` -> complete CITI *Data or Specimens Only Research* -> verify government ID -> sign DUA -> place CSV.GZ in `data/ami_vs_panic/raw/mimic_iv_ed/`. |
| **Mendeley Zheen Erbil Heart Attack** (`10.17632/wmhctcrt5v.1`) | `CC BY 4.0` (`HTTP 401` on automated API probe) | Download `Medicaldataset.csv` (`1,319` rows) manually in browser into `data/ami_vs_panic/raw/mendeley_erbil_heart_attack/`. |
| **Stanford AIMI EchoNet-Dynamic** | Stanford Non-Commercial DUA (>7 GB video) | Accept DUA on `echonet.github.io/dynamic/` before enabling `echonet_dynamic_lvef`. |
| **Framingham Heart Study Teaching Subset** | NHLBI BioLINCC Educational Terms | Explicitly excluded from clinical model training: BioLINCC applies statistical anonymization alterations unsuitable for formal research validation, and Kaggle mirrors lack institutional provenance. |
