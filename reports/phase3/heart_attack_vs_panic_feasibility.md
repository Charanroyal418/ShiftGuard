# ShiftGuard Phase 3 Feasibility Report: Acute Heart Attack vs. Panic Attack Differentiation

## Status: STRICTLY DISABLED / NOT SUPPORTED BY AVAILABLE DATA

After completing Phase 2 dataset discovery and Phase 3 schema inspection, **no dataset currently available in ShiftGuard supports training, validating, or deploying an Acute Heart Attack (AMI) vs. Panic Attack classifier**.

---

## 1. Labels & Datasets Currently Available in ShiftGuard

| Dataset | Verified Label Type | Available Setting | Why It Cannot Support AMI vs. Panic Differentiation |
| :--- | :--- | :--- | :--- |
| **UCI Heart Disease (ID 45)** (`n=920`) | Chronic angiographic CAD stenosis (`num > 0`) | Outpatient / cardiology catheterization referral | Absence of CAD (`num == 0`) means <50% chronic coronary narrowing — **never** a panic attack diagnosis. |
| **UCI Z-Alizadeh Sani (ID 412)** (`n=303`) | Chronic angiographic CAD (`Cath`: `Cad` / `Normal`) | Cardiology referral cohort | Same limitation: `Normal` angiography does **not** establish acute panic attack. |
| **PhysioNet PTB-XL / PTB-XL+** (`n=21,799`) | Cardiologist SCP-ECG findings (`NORM`, `MI`, `STTC`, `CD`, `HYP`) | 10-second resting 12-lead ECG archive | Electrocardiographic `NORM` or `MI` patterns alone cannot rule out NSTEMI/ACS and contain zero panic disorder outcomes or serial troponin trajectories. |
| **UCI Echocardiogram (ID 38)** (`n=74` labeled) | 1-year post-MI survival (`alive_at_1`) | Post-heart-attack follow-up | Post-event survival cohort only; unrelated to acute undifferentiated chest-pain triage. |
| **Mendeley Erbil Heart Attack** (`blocked HTTP 401`) | Binary acute `Result`, single-point `CK-MB` & `Troponin` | Emergency snapshot (unavailable automatically) | Even if downloaded manually, contains **zero panic attack labels**, no serial troponin timestamps, no symptom onset duration, and no psychiatric/panic comorbidity adjudication. |

---

## 2. Supported Research Tasks in Phase 3–4
1. **Chronic Heart Disease (CAD) Prediction & Cross-Site Shift:** Supported via UCI Heart Disease (Cleveland + 4-site LOSO) and harmonized out-of-sample external validation via Z-Alizadeh Sani.
2. **ECG Abnormality & Rhythm Statement Screening:** Supported via patient-disjoint PTB-XL + PTB-XL+ structured ECG features (`NORM` vs abnormal and auxiliary `MI` ECG statement detection).
3. **Exploratory Structural ECHO Survival Baseline:** Limited `n=74` tabular post-MI benchmark on UCI Echocardiogram.
4. **Conservative Emergency Red-Flag Triage Interface (No ML Classifier):** Future safety rule layer reminding users never to use a single normal ECG or single troponin to rule out acute myocardial infarction, and never to suppress urgent medical escalation.

---

## 3. Additional Data & Expert Clinical Validation Needed
To responsibly research acute chest-pain differential diagnosis involving AMI vs. panic attack vs. non-cardiac chest pain in future work, an IRB/ethics-approved acute ED cohort is required containing:
- **Serial high-sensitivity cardiac troponin (`hs-cTnI` / `hs-cTnT`)** values, exact assay units, 99th-percentile URL cutoffs, and blood-draw timestamps relative to chest-pain onset.
- **Presentation 12-lead ECGs + vital signs** (`SBP`, `DBP`, `HR`, `RR`, `SpO2`), diaphoresis, pain radiation, syncope, prior cardiovascular disease, and prior panic disorder history.
- **Independent multi-label expert adjudication** (Cardiology + Emergency Medicine + Psychiatry chart review) allowing **co-occurring diagnoses** (confirmed AMI, unstable angina, clinically established panic attack, other non-cardiac chest pain, or unresolved presentation) so neither healthy patients nor non-CAD patients are mislabeled as panic attacks.
