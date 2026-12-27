# ShiftGuard Phase 2 — Dataset Feasibility & Provenance Report

> **Academic Research Disclaimer:** ShiftGuard is an academic research prototype. None of the evaluated datasets establish diagnostic authorization for clinical emergency triage.
> **Execution Status Note:** **UCI Heart Disease (ID 45)**, **UCI Z-Alizadeh Sani (ID 412)**, **PhysioNet PTB-XL + PTB-XL+**, and **UCI Echocardiogram (ID 38)** are downloaded, SHA-256 verified, audited ([validation_summary.json](validation_summary.json)), and prepared without imputing missing values or fitting scalers; all 12 tests in `pytest tests\ -v` passed. **Mendeley Erbil Heart Attack** API probing returned `401 Unauthorized` (documented under manual fallback; **no panic attack labels regardless**), and **MIMIC-IV-ED** / **EchoNet-Dynamic** remain blocked pending user credentialing/DUA approval.

---

## 1. Candidate Dataset Inventory & Feasibility Matrix

| Task | Dataset | Downloaded? | Records (Verified) | Labels | License / Access | Suitable? | Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A: General Heart Disease** | **UCI Heart Disease (ID 45)** — Cleveland, Hungarian, Switzerland, VA Long Beach | **Yes** (SHA-256 verified, `heart+disease.zip`) | **920** across 4 cohorts (Cleveland 303, Hungarian 294, Switzerland 123, VA 200) | Binary `target_cad` (`num > 0`: 509 positive / 411 negative; `num` 0–4) | **CC BY 4.0** (Public Open) | **Yes — Primary Training & Shift Cohort** | Missing BMI, HDL/LDL/TG, HbA1c, eGFR, smoking, troponin; 172 `chol=0` & 1 `trestbps=0` impossible zeros flagged/masked; 12 negative `oldpeak` outliers flagged; heavy `ca`/`thal` missingness outside Cleveland. |
| **E: External Validation** | **UCI Z-Alizadeh Sani (ID 412)** (Shaheed Rajaei Center, Tehran) | **Yes** (SHA-256 verified, `z+alizadeh+sani.zip`) | **303** patients, **56** columns (0 missing, 0 duplicates) | `Cath` (`Cad` = 216, `Normal` = 87) | **CC BY 4.0** (Public Open) | **Yes — Independent External Cohort (Harmonized Subset)** | Single center; lacks `ca`, `thal`, `slope`, `oldpeak`, `thalach`; `Sex` contains `'Fmale'` spelling quirk & chest-pain attributes are `'Y'`/`'N'` flags (normalized in cleaning). |
| **C: ECG (Structured & Metadata)** | **PhysioNet PTB-XL v1.0.3** (`ptbxl_database.csv`, `scp_statements.csv`) + **PTB-XL+ v1.0.1** (`unig_features.csv`) | **Yes** (SHA-256 verified) | **21,799** ECGs (**18,869** unique `patient_id`s); **21,795** Uni-G feature rows (749 cols) | Cardiologist-validated 71 SCP-ECG statements (`NORM`, `MI`, `STTC`, `CD`, `HYP`, `RHYTHM`) | **CC BY 4.0** (Public Open) | **Yes — ECG Abnormality & Rhythm Module** | Represents resting ECG findings/statements, **not** acute ED serial-troponin AMI confirmation or panic differentiation; mandatory `patient_id` grouping (up to 10 ECGs/patient) to stop leakage. |
| **D: Structured ECHO** | **UCI Echocardiogram (ID 38)** | **Yes** (SHA-256 verified, `echocardiogram.zip`) | **131** valid rows (13 cols) + **1** malformed row quarantined (`line 50`) | `alive_at_1` (`0`: 50, `1`: 24, **57 missing** = 43.51%) | **UCI Open / CC BY 4.0** (Public Open) | **Limited / Baseline Schema Only** | Very small labeled sample (`n=74`); line 50 has malformed CSV delimiters (`14` fields vs `13`, quarantined); `survival_months` & `still_alive` leak target if included; lacks LVEF% and Doppler metrics. |
| **D: Modern Video/LVEF ECHO** | **Stanford AIMI EchoNet-Dynamic** | **No (Blocked: DUA Required)** | 10,030 A4C echo clips + `FileList.csv` | Continuous `EF` (LVEF%), `ESV`, `EDV` | **Stanford Non-Commercial DUA** | **Suitable after user DUA approval** | Requires registration, Stanford AIMI DUA acceptance, and >7 GB storage for full video clips. |
| **B: Acute Biomarker Snapshot** | **Zheen Hospital Erbil Heart Attack Dataset** (Mendeley DOI `10.17632/wmhctcrt5v.1`) | **No (API probe returned `401 Unauthorized`; manual browser download fallback available)** | ~1,319 patient snapshots (official documentation) | Binary acute `Result` (`1`/`0`) with `Troponin` & `CK-MB` | **CC BY 4.0** | **Partial (Acute Troponin Study Only — NOT Panic Differentiation)** | Single-point troponin/CK-MB without serial timestamps, assay unit metadata, ECG waveforms, chest pain onset/character, or **any panic attack labels**. |
| **B: Longitudinal ED Chest Pain** | **PhysioNet MIMIC-IV + MIMIC-IV-ED v2.2 (+ MIMIC-IV-ECG)** | **No (Blocked: Credentialing Required)** | Large multi-year BIDMC ED & ICU EHR cohort | ICD discharge codes + triage vitals + serial lab events | **PhysioNet Credentialed Health Data License 1.5.0** | **Partially suitable (after CITI/DUA)** | Requires user CITI training + PhysioNet credentialing; ICD codes capture billing diagnoses rather than adjudicated ED panic-vs-AMI ground truth. |
| **B: Acute Heart Attack vs. Panic Attack** | **Paired Clinically Adjudicated Acute AMI + Panic Attack Dataset** | **None Available Publicly** | **0 verified public paired datasets** | N/A | N/A | **NOT FEASIBLE with open datasets** | No accessible public clinical dataset contains paired acute chest pain encounters with adjudicated AMI outcomes, adjudicated panic attack diagnoses, comorbidity overlap, ECG, and serial hs-troponin. |

---

## 2. Explicit Feasibility Answers

### 1. Which dataset should we use for the initial heart disease model?
Use **UCI Heart Disease (ID 45)** — specifically starting with the **Cleveland** cohort (complete `ca`/`thal` coverage, ~303 records) as the primary baseline and **Hungarian, Switzerland, and VA Long Beach** as cross-site distribution-shift cohorts (supporting pooled vs. Leave-One-Site-Out evaluation).

### 2. Which independent dataset can support external validation?
Use **UCI Z-Alizadeh Sani (ID 412)** (303 patients collected independently in Tehran, Iran, with coronary angiography `Cath` >=50% stenosis matching UCI's angiographic `num > 0` definition). External validation **must** use only the strictly harmonized overlapping feature subset (`age`, `sex`, `trestbps`, `fbs > 120`, harmonized chest-pain/ECG flags) and remain completely excluded from training, imputation, and scaling fit steps.

### 3. Can we train an acute heart attack model with the available data?
- **Only with severe caveats.** Open chronic CAD datasets (UCI ID 45, Z-Alizadeh Sani) measure chronic obstructive CAD rather than acute coronary plaque rupture / emergency NSTEMI/STEMI.
- The open **Mendeley Erbil Heart Attack Dataset** (if resolved by the local script) provides single-point `CK-MB`, `Troponin`, heart rate, and blood pressure, which permits exploratory acute-biomarker modeling **only** with explicit warnings that single-point troponin without onset time/serial change cannot rule out acute myocardial infarction, and its assay units are undocumented in raw headers.
- True longitudinal ED chest-pain modeling requires **PhysioNet MIMIC-IV + MIMIC-IV-ED** (credentialed access) or hospital ED registry data.

### 4. Can we genuinely train a heart attack versus panic attack model?
**NO.** Thorough review confirms that **no publicly accessible clinical dataset** provides paired acute chest-pain presentations with clinically adjudicated **acute myocardial infarction** labels alongside clinically established **panic attack** diagnoses (allowing co-occurrence and "other/uncertain" outcomes) plus acute vitals, ECG, and serial hs-troponin.
- Training a panic classifier on negative CAD labels (`num == 0`), anxiety symptom questionnaires, or synthetic patient records violates clinical safety and scientific integrity.
- **Required Phase 4 Action:** Keep the panic-vs-heart-attack classifier **strictly disabled**. Implement only:
  1. A rule-based **Acute Red-Flag Safety & Escalation Layer** (warning never to delay emergency care or rule out ACS from a single normal ECG or single troponin),
  2. The **research data schema & feasibility documentation**, and
  3. The formal **clinical data acquisition plan** below.

#### Legitimate Future Clinical Data Acquisition Plan (Panic Attack vs. AMI Research)
1. **Ethics & IRB Approval:** Submit an observational retrospective + prospective emergency-department chest-pain study protocol (institutional ethics committee / IRB approval + HIPAA/DISHA/GDPR de-identification safeguards).
2. **Inclusion Criteria:** Consecutive adult ED presentations with acute chest pain / equivalent symptoms (within 24h of onset).
3. **Required Prospective/Chart-Adjudicated Data Fields:**
   - Serial hs-cTnI / hs-cTnT measurements (`0h`, `1h`/`2h`/`3h`) with assay manufacturer, 99th-percentile URL, and exact blood-draw timestamps relative to symptom onset.
   - 12-lead ECG at presentation + serial ECGs interpreted by board-certified clinicians.
   - Structured acute vitals (`SBP`, `DBP`, `HR`, `RR`, `SpO2`, temperature) and clinical symptom profile (onset speed, duration, diaphoresis, radiation, dyspnea, syncope, subjective panic/doom, DSM-5 panic criteria).
   - **Independent Multi-Label Adjudication:** Adjudicate *Type 1/2 AMI*, *Unstable Angina / Non-AMI Cardiac*, *Clinically Established Panic Attack / Acute Anxiety*, *Non-Cardiac Other (GERD/MSK/PE)*, and *Indeterminate/Unresolved*, explicitly allowing **co-occurring cardiac + panic labels** rather than forcing a binary trade-off.
4. **External Validation Site:** Hold out a second ED hospital site from training to verify robustness under triage prevalence and assay shift.

### 5. Which ECG and ECHO features can we actually use?
- **ECG:**
  - From **UCI Heart Disease**: resting ECG category (`restecg`), exercise ST depression (`oldpeak`), peak ST slope (`slope`), maximum HR (`thalach`).
  - From **PhysioNet PTB-XL & PTB-XL+** (`unig_features.csv` + `ptbxl_database.csv`): structured intervals/durations/amplitudes (PR, QRS, QT, QTc, heart rate, ST/T-wave features) and cardiologist-validated `NORM` / `MI` / `STTC` / `CD` / `HYP` / rhythm statements — **strictly split by `patient_id` / `strat_fold`** and interpreted as **ECG abnormality detection**, not standalone AMI diagnosis.
- **ECHO:**
  - From **Z-Alizadeh Sani**: `EF-TTE` (ejection fraction %) and `Region with RWMA` (regional wall motion abnormality).
  - From **UCI Echocardiogram**: `fractional_shortening`, `epss`, `lvdd`, `wall_motion_score`, `wall_motion_index`, `pericardial_effusion` (post-MI survival context only, excluding leaky `survival_months`, `still_alive`, `mult`, and quarantining malformed line 50).
  - Full video LVEF modeling requires user DUA approval for **Stanford EchoNet-Dynamic**.

### 6. Which features or labels are missing?
- **Unavailable in open primary tabular CAD data (UCI ID 45):** Height, weight, BMI, diastolic BP, resting heart rate, HDL, LDL, triglycerides, HbA1c, creatinine, eGFR, troponin, CRP, smoking history, family history, medication history, serial biomarker timestamps, and adjudicated panic disorder diagnoses.
- **Do NOT fabricate or synthesize** missing clinical attributes across unrelated cohorts.

### 7. Which datasets require additional access or approval?
1. **PhysioNet MIMIC-IV / MIMIC-IV-ED / MIMIC-IV-ECG** (Credentialed Health Data License 1.5.0 — requires CITI course + credentialing + DUA).
2. **Stanford AIMI EchoNet-Dynamic** (Stanford Non-Commercial DUA — requires user registration and approval).

### 8. What can we implement now, and what must remain disabled?
- **Implement Starting Phase 3 (once local downloads are verified):**
  - Core chronic heart disease / angiographic CAD prediction & reliability evaluation on **UCI Heart Disease (4 sites)** with Leave-One-Site-Out & missingness robustness, plus harmonized external validation on **Z-Alizadeh Sani**.
  - Separate **ECG Abnormality / Rhythm Classifier** on structured **PTB-XL / PTB-XL+** features with `patient_id` group splitting.
  - Exploratory **ECHO Structural Profile** schema/baseline on `UCI Echocardiogram` + Z-Alizadeh `EF-TTE`/`RWMA` (clearly separated from primary prediction).
- **Keep Strictly Disabled:**
  - **Heart Attack vs. Panic Attack ML Classifier** (must remain disabled due to absence of paired clinically adjudicated outcomes).
  - **MIMIC-IV-ED & EchoNet-Dynamic training pipelines** (remain as schemas/interfaces marked `access_approval_required` unless the user independently obtains credentials).
