# Access & Credential Requirements for Restricted / Large Datasets

In accordance with ShiftGuard's non-negotiable scientific and legal rules, no authentication walls, Data Use Agreements (DUAs), or credential checks are bypassed. Below are the exact user-completed requirements for datasets that cannot be automatically fetched without approval.

---

## 1. PhysioNet MIMIC-IV, MIMIC-IV-ED v2.2 & MIMIC-IV-ECG (Task B / Acute Longitudinal EHR)
- **Official URL:** [https://physionet.org/content/mimic-iv-ed/2.2/](https://physionet.org/content/mimic-iv-ed/2.2/)
- **License:** PhysioNet Credentialed Health Data License 1.5.0
- **Why Restricted:** Contains de-identified clinical emergency-department encounters, triage vitals, serial laboratory values (including Troponin T/I timestamps), and ICD diagnoses from Beth Israel Deaconess Medical Center.
- **Exact Steps Required (User Action Needed):**
  1. Register a PhysioNet account using an institutional/academic email.
  2. Complete the required **CITI Program** human-subjects training (*Data or Specimens Only Research*) and submit the completion certificate on PhysioNet.
  3. Obtain PhysioNet credentialing approval (requires faculty/supervisor reference check).
  4. Electronically sign the **PhysioNet Credentialed Health Data Use Agreement**.
  5. Configure local PhysioNet credentials or download authorized subsets into `datasets/raw/acute_cardiac/` (never commit to Git).
- **Important Scientific Caveat:** Even after MIMIC-IV-ED credentialing, ICD discharge codes (`I21` for AMI vs. `F41.0` for panic disorder) reflect billing/discharge coding rather than prospective paired clinical adjudication at initial ED chest-pain presentation, and acute panic comorbidity may be under-coded.

---

## 2. Stanford AIMI EchoNet-Dynamic (Task D / Echocardiography Videos & LVEF CSVs)
- **Official URL:** [https://echonet.github.io/dynamic/](https://echonet.github.io/dynamic/)
- **License:** Stanford University Center for Artificial Intelligence in Medicine & Imaging (AIMI) Non-Commercial Research Data Use Agreement
- **Size Notice:** Full apical-4-chamber echocardiogram video archive exceeds ~7 GB (10,030 `.avi` videos + `FileList.csv` & `VolumeTracings.csv`).
- **Exact Steps Required (User Action Needed):**
  1. Visit the Stanford AIMI portal / EchoNet-Dynamic access form.
  2. Register with academic affiliation and accept the Non-Commercial Research DUA.
  3. Download `FileList.csv` (LVEF/ESV/EDV structured targets) first into `datasets/raw/echo/` before deciding whether full video clips are needed for Phase 5.

---

## 3. PhysioNet PTB-XL Full Raw 12-Lead Waveforms (Optional Phase 5 Extension)
- **Official URL:** [https://physionet.org/content/ptb-xl/1.0.3/](https://physionet.org/content/ptb-xl/1.0.3/)
- **License:** CC BY 4.0 (Public Open Access — no credentialing required)
- **Size Notice:** Phase 2 scripts intentionally download **only** the structured CSV metadata (`ptbxl_database.csv`, `scp_statements.csv`) and structured PTB-XL+ feature tables (`unig_features.csv`, `feature_description.csv`), avoiding the ~1.7 GB WFDB `.dat`/`.hea` waveform archive until Phase 5 deep-signal modeling is explicitly requested.

---

## 4. Mendeley Data — Zheen Hospital Erbil Heart Attack Dataset (DOI: `10.17632/wmhctcrt5v.1`)
- **Official URL:** [https://data.mendeley.com/datasets/wmhctcrt5v/1](https://data.mendeley.com/datasets/wmhctcrt5v/1)
- **License:** CC BY 4.0
- **Note:** `scripts/download_datasets.py` probes Mendeley's public API endpoint automatically. If Mendeley changes API file-resolution or serves a browser challenge, download the CSV manually from the official page into `datasets/raw/acute_cardiac/` without bypassing anti-bot protections.
