# AMI vs. Panic Attack Research — Dataset Sources, Licenses & Access Rules

ShiftGuard uses **only** legitimate, officially published datasets and strictly obeys access controls, Data Use Agreements (DUAs), and creative-commons attribution terms. **Zero synthetic clinical records or fabricated labels are used.**

---

## 1. Open-Access Datasets (Automated Download Permitted)

### A. MIMIC-IV-ED Demo v2.2 (PhysioNet)
- **Official Source:** https://physionet.org/content/mimic-iv-ed-demo/2.2/ (DOI: `10.13026/jzz5-vs76`)
- **Direct Open Files:** `https://physionet.org/files/mimic-iv-ed-demo/2.2/` (`edstays.csv.gz`, `diagnosis.csv.gz`, `triage.csv.gz`, `vitalsign.csv.gz`, `medrecon.csv.gz`, `pyxis.csv.gz`, `SHA256SUMS.txt`, `LICENSE.txt`)
- **License:** Open Data Commons Open Database License v1.0 (**ODbL-1.0**)
- **Access Type:** Public open access (no credentialing required)
- **Scope & Limitations:** 100-patient emergency department subset (~222 ED stays). Useful for schema verification and pipeline testing, **not** statistically sufficient for training an ED AMI vs. panic attack classifier.

### B. Impending Panic Symptoms Dataset (Zenodo / Scientific Data 2024)
- **Official Source:** https://doi.org/10.5281/zenodo.14184111
- **Zenodo API Metadata:** `https://zenodo.org/api/records/14184111`
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Access Type:** Public open access (~803 MB total archive; curated `merged_df.feather` + questionnaires/wearable files)
- **Scope & Limitations:** Prospective longitudinal outpatient digital-phenotyping study of 50 recruited (43 analyzed) psychiatric mood/anxiety patients across 3,969 person-days (`254` Day-Before-Panic `DBP` events). **Does not** contain acute ED chest-pain encounters, troponin assays, or 12-lead ECG AMI labels, so it cannot be pooled with cardiac ED cohorts as an acute differential classifier.

### C. Zheen Hospital Erbil Heart Attack Dataset (Mendeley Data)
- **Official Source:** https://data.mendeley.com/datasets/wmhctcrt5v/1 (DOI: `10.17632/wmhctcrt5v.1`)
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Access Type:** Public API probe (`https://api.data.mendeley.com/datasets/wmhctcrt5v?version=1`); may require manual browser download (`Medicaldataset.csv`) if anonymous API file fetch returns HTTP 401.
- **Scope & Limitations:** 1,319 single-point cardiac biomarker records (`Age`, `Gender`, `Heart Rate`, `SBP`, `DBP`, `Blood Sugar`, `CK-MB`, `Troponin`, `Result`). Contains **zero** panic attack labels.

---

## 2. Credentialed Datasets (Manual User Approval Required — Never Bypassed)

### A. Full MIMIC-IV-ED v2.2 (PhysioNet)
- **Official Source:** https://physionet.org/content/mimic-iv-ed/2.2/
- **License:** **PhysioNet Credentialed Health Data License 1.5.0**
- **Manual Credentialing Steps Required:**
  1. Register an account at https://physionet.org/.
  2. Complete an approved human-subjects training course (e.g., **CITI Program — Data or Specimens Only Research**) and upload the completion certificate to your PhysioNet profile.
  3. Complete PhysioNet identity verification with government-issued ID.
  4. Electronically sign the **PhysioNet Credentialed Health Data Use Agreement (DUA)** on the MIMIC-IV-ED v2.2 project page.
  5. After approval, place downloaded CSV/CSV.GZ files (`edstays.csv.gz`, `triage.csv.gz`, `vitalsign.csv.gz`, `diagnosis.csv.gz`) in `data/ami_vs_panic/raw/mimic_iv_ed/`.

### B. MC-MED — Multimodal Clinical Monitoring in the Emergency Department (PhysioNet)
- **Official Source:** https://physionet.org/content/mc-med/
- **License:** **PhysioNet Credentialed Health Data License 1.5.0**
- **Manual Credentialing Steps Required:** Same PhysioNet account, CITI training, ID verification, and signed DUA as MIMIC-IV-ED. Provides continuous ED physiological waveforms (ECG/PPG/respiration) paired with EHR data.
