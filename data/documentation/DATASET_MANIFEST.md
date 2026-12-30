# ShiftGuard — Phase 2 Unified Dataset Manifest (`data/documentation/`)

| Dataset ID | Dataset Name | Role | Source URL | Licence | Sample Count | Format | Target Variable | Intended Model / Use |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `uci_heart_cleveland` | UCI Heart Disease (Cleveland) | Primary | https://archive.ics.uci.edu/dataset/45/heart+disease | CC BY 4.0 | 303 | CSV | `num > 0` | `heart_disease_cleveland` |
| `uci_heart_multisite` | UCI Heart Disease (4 Sites) | Primary | https://archive.ics.uci.edu/dataset/45/heart+disease | CC BY 4.0 | 920 (`918` dedup) | CSV | `num > 0` | `heart_disease_multisite` |
| `z_alizadeh_sani_cad` | UCI Z-Alizadeh Sani (Tehran) | Primary & Ext Val | https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani | CC BY 4.0 | 303 | XLSX | `Cath` | `z_alizadeh_sani_cad` & `heart_disease_harmonized_external` |
| `ptbxl_ecg_structured` | PhysioNet PTB-XL + PTB-XL+ | Primary | https://physionet.org/content/ptb-xl-plus/1.0.1/ | CC BY 4.0 | 21,799 (`21,795` matched) | CSV | `target_ecg_abnormal` | `ecg_abnormality_ptbxl` |
| `uci_echocardiogram` | UCI Echocardiogram (ID 38) | Primary | https://archive.ics.uci.edu/dataset/38/echocardiogram | CC BY 4.0 | 131 parsed (`74` labeled) | CSV | `alive_at_1` | `echo_post_mi_survival_baseline` |
| `uci_heart_failure_clinical_records` | UCI Heart Failure (ID 519) | Supplementary Open | https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records | CC BY 4.0 | 299 | ZIP / CSV | `DEATH_EVENT` | External cardiac survival benchmark |
| `uci_statlog_heart_overlap_audit` | UCI Statlog Heart (ID 145) | Overlap Audit Only | https://archive.ics.uci.edu/dataset/145/statlog+heart | CC BY 4.0 | 270 | ZIP / `.dat` | `heart disease` | Duplicate-overlap check vs. Cleveland |
| `physionet_ptb_diagnostic_ecg` | PhysioNet PTB Diagnostic ECG | Supplementary Open | https://physionet.org/content/ptbdb/1.0.0/ | ODC-BY 1.0 | 549 records / 290 subj | WFDB Index | Clinical dx | External ECG provenance |
| `mimic_iv_ed_demo` | MIMIC-IV-ED Demo v2.2 | AMI vs. Panic | https://physionet.org/content/mimic-iv-ed-demo/2.2/ | ODbL-1.0 | 222 stays / 64 subj | CSV.GZ | ICD AMI / Panic | Schema & feasibility audit |
| `impending_panic_symptoms` | Impending Panic (Zenodo 14184111) | AMI vs. Panic | https://zenodo.org/records/14184111 | CC BY 4.0 | 3,969 person-days | Feather / XLSX | `panic` (DBP) | Outpatient panic research only |
| `mendeley_erbil_heart_attack` | Zheen Hospital Erbil Heart Attack | Restricted Probe | https://data.mendeley.com/datasets/wmhctcrt5v/1 | CC BY 4.0 | 1,319 | CSV | `Result` (Troponin/CK-MB) | Manual fallback needed (`HTTP 401`) |
| `physionet_mimic_iv_ed_full` | MIMIC-IV-ED v2.2 & MC-MED | Restricted Manual | https://physionet.org/content/mimic-iv-ed/2.2/ | PhysioNet 1.5.0 | Large ED EHR | CSV.GZ / WFDB | ED ICD AMI / Panic | Requires CITI + ID + DUA |
| `stanford_echonet_dynamic` | Stanford EchoNet-Dynamic | Restricted Manual | https://echonet.github.io/dynamic/ | Stanford DUA | 10,030 videos | AVI / CSV | `LVEF%` | Requires Stanford DUA |
| `framingham_biolincc_teaching` | Framingham Teaching Subset | Restricted Not Used | https://biolincc.nhlbi.nih.gov/teaching/ | BioLINCC Terms | 4,434 / 11,627 | CSV / SAS | `10-yr CHD` | Altered anonymization; unsuitable for clinical validation |
