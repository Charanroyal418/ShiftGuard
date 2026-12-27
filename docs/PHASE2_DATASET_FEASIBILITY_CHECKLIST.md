# Phase 2 — Dataset Feasibility & Provenance Checklist

This checklist governs **Phase 2 (Dataset Research & Preparation)** before any model training occurs. No synthetic medical records may be fabricated to fill unavailable modalities.

---

## 1. General Heart Disease Prediction (Dataset A)
- **Candidate Primary Source:** UCI Machine Learning Repository — Heart Disease (`ID 45`: Cleveland, Hungarian, Switzerland, VA Long Beach).
- **License / Access:** Public academic dataset (CC BY 4.0 / UCI open access).
- **Checklist:**
  - [ ] Verify exact record counts, column names, delimiter consistency, and target encoding (`0` vs `1–4` vs Statlog `1`/`2`) per site.
  - [ ] Audit impossible zero measurements (`chol == 0`, `trestbps == 0`), missingness (`ca`, `thal`, `slope`), and exact feature duplicates.
  - [ ] Document unavailable attributes explicitly (Height, Weight, BMI, Diastolic BP, Resting HR, HDL, LDL, Triglycerides, HbA1c, Creatinine, eGFR, Smoking, Family History, Medications).

---

## 2. Acute Heart Attack vs. Panic Attack Differentiation (Dataset B)
- **Scientific Requirement:** Must contain **acute chest pain presentations** with **clinically adjudicated outcomes** (confirmed AMI vs. clinically established panic attack vs. other non-cardiac/cardiac causes vs. uncertain), serial high-sensitivity troponin with timestamps, ECG findings, and acute vitals.
- **Known Public-Data Feasibility Check:**
  - [ ] Verify whether any locally available or public open-access dataset contains **paired acute chest pain + confirmed AMI + clinically established panic attack labels + serial troponin**.
  - [ ] **Mandatory Contingency:** Public datasets (UCI, Z-Alizadeh Sani, PTB-XL, MIMIC-IV demo) do **not** provide paired clinically adjudicated *panic attack vs. acute myocardial infarction* labels with serial hs-troponin and anxiety/panic disorder ground truth.
  - [ ] If unavailable in Phase 2:
    1. Document the exact evidence gap and missing measurements.
    2. Keep the differentiation classifier **strictly disabled** (never train on ordinary chronic CAD labels).
    3. Implement only the conservative **Safety Layer** and research schema/data-acquisition plan (e.g., IRB/ethics-approved ED chest-pain registry).

---

## 3. ECG Investigation Data (Dataset C)
- **Candidate Public Sources:** PTB-XL (PhysioNet, 21,799 12-lead ECGs, CC BY 4.0) or MIT-BIH Arrhythmia Database.
- **Checklist:**
  - [ ] Check whether local storage/bandwidth allows downloading PTB-XL or whether structured ECG summary indicators (`restecg`, `oldpeak`, `slope`) from UCI are used initially.
  - [ ] Confirm patient-level split identifiers (`patient_id`) to prevent leakage across multiple recordings from the same patient.
  - [ ] Keep ECG abnormality detection strictly separate from AMI diagnosis.

---

## 4. Echocardiography (ECHO) Data (Dataset D)
- **Candidate Public Sources:** EchoNet-Dynamic (Stanford, requires dataset agreement/download) or structured clinical ECHO registries.
- **Checklist:**
  - [ ] Confirm access/storage feasibility for structured ECHO parameters (`LVEF`, chamber dimensions, wall thickness, valve findings, wall-motion).
  - [ ] If unavailable locally, keep the ECHO module as a schema/integration interface marked `awaiting_dataset`.

---

## 5. External Validation Cohort (Dataset E)
- **Candidate Public Source:** Z-Alizadeh Sani CAD Dataset (UCI / Mendeley, ~303 patients, coronary angiography `Cath` label).
- **Checklist:**
  - [ ] Verify exact feature overlap with Dataset A (`age`, `sex`, `trestbps`, `fbs`, `cp`) and document incompatibilities (`chol` only estimable via `LDL + HDL + TG/5`; 7 UCI stress/fluoroscopy features absent).
  - [ ] Ensure zero patient overlap and evaluate only on compatible harmonized subsets.
