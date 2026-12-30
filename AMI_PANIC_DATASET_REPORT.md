# AMI vs. Panic Attack — Dataset Audit & Compatibility Report

> **Clinical Safety Notice:** Academic research prototype only. Never use any model or score to rule out acute myocardial infarction or dismiss possible cardiac symptoms.

- **Generated (UTC):** `2026-12-30T13:49:29Z`
- **Cross-Dataset Pooling Allowed:** `False`
- **Single-Source ED Modeling Eligible:** `False`
- **Eligibility Verdict:** Insufficient paired classes inside 'mimic_iv_ed_demo': found 2 unique AMI patient(s) and 0 unique strict panic-disorder patient(s) (minimum 20 distinct patients per class required for patient-disjoint CV/testing).

## 1. Audited Datasets

### `mimic_iv_ed_demo`
- **Present Locally:** `True` (`analyzed_and_standardized`)
- **total_ed_stays:** `222`
- **unique_patients:** `64`
- **confirmed_ami_stays:** `2`
- **strict_panic_disorder_stays:** `0`
- **broad_anxiety_stays_separate:** `1`
- **dual_ami_and_panic_or_anxiety_stays:** `0`

### `mimic_iv_ed_full`
- **Present Locally:** `False` (`not_downloaded`)

### `impending_panic_symptoms`
- **Present Locally:** `True` (`analyzed_longitudinal_outpatient`)
- **total_person_day_records:** `3969`
- **positive_dbp_events:** `254`

### `mendeley_erbil_heart_attack`
- **Present Locally:** `False` (`not_downloaded`)

## 2. Cross-Dataset Compatibility Assessment

- Setting mismatch: Impending Panic (Zenodo 14184111) tracks outpatient psychiatric wearables/diaries, whereas MIMIC-IV-ED and Erbil capture acute emergency/hospital encounters.
- Sampling unit mismatch: person-day Day-Before-Panic (DBP) rows are temporally correlated longitudinal days, incompatible with single-stay ED visits.
- Feature & leakage mismatch: troponin/CK-MB/blood pressure exist in cardiac cohorts but are 100% missing in Impending Panic; psychological scales (BSQ/ACQ/CTQ) exist only in Impending Panic. A pooled model would learn dataset origin instead of physiology.
- Label safety rule: non-MI rows in Erbil or MIMIC cannot be assumed to represent panic attacks.
