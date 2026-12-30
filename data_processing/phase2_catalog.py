"""Phase 2 dataset catalog covering existing cohorts, supplementary open datasets, and restricted sources."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_ROOT / "raw"
DATA_PROCESSED_DIR = DATA_ROOT / "processed"
DATA_EXTERNAL_DIR = DATA_ROOT / "external"
DATA_AMI_PANIC_DIR = DATA_ROOT / "ami_vs_panic"
DATA_DOCS_DIR = DATA_ROOT / "documentation"


@dataclass(frozen=True)
class Phase2DatasetEntry:
    dataset_id: str
    dataset_name: str
    role: str  # "existing_primary" | "supplementary_open" | "overlap_audit_only" | "ami_vs_panic_research" | "restricted_manual"
    official_source: str
    download_urls: tuple[str, ...]
    license_name: str
    access_type: str  # "public_open" | "public_api_probe" | "credentialed_dua" | "dua_restricted"
    original_sample_count: str
    file_format: str
    target_variable: str
    features_summary: str
    intended_model_or_use: str
    target_dir: str
    extract_zip: bool = False
    automated_download_allowed: bool = True
    notes: str = ""


PHASE2_DATASET_CATALOG: tuple[Phase2DatasetEntry, ...] = (
    # --- Existing 6 Primary Cohorts (preserved in datasets/raw/) ---
    Phase2DatasetEntry(
        dataset_id="uci_heart_cleveland",
        dataset_name="UCI Heart Disease — Cleveland Cohort (ID 45)",
        role="existing_primary",
        official_source="https://archive.ics.uci.edu/dataset/45/heart+disease",
        download_urls=("https://archive.ics.uci.edu/static/public/45/heart+disease.zip",),
        license_name="CC BY 4.0",
        access_type="public_open",
        original_sample_count="303 patients",
        file_format="ZIP / CSV (.data)",
        target_variable="num > 0 (binary angiographic CAD >=50% stenosis)",
        features_summary="13 clinical/stress attributes (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal)",
        intended_model_or_use="heart_disease_cleveland (Random Forest baseline)",
        target_dir="datasets/raw/heart_disease",
        extract_zip=True,
    ),
    Phase2DatasetEntry(
        dataset_id="uci_heart_multisite",
        dataset_name="UCI Heart Disease — 4 Hospital Sites Pooled (ID 45)",
        role="existing_primary",
        official_source="https://archive.ics.uci.edu/dataset/45/heart+disease",
        download_urls=("https://archive.ics.uci.edu/static/public/45/heart+disease.zip",),
        license_name="CC BY 4.0",
        access_type="public_open",
        original_sample_count="920 rows (Cleveland 303 + Hungarian 294 + Switzerland 123 + VA Long Beach 200; 2 duplicate feature rows)",
        file_format="ZIP / CSV (.data)",
        target_variable="num > 0 (binary angiographic CAD)",
        features_summary="Same 13 clinical attributes with substantial site-specific missingness (Switzerland chol==0; Hungary/VA missing ca/thal)",
        intended_model_or_use="heart_disease_multisite (Logistic Regression baseline)",
        target_dir="datasets/raw/heart_disease",
        extract_zip=True,
    ),
    Phase2DatasetEntry(
        dataset_id="z_alizadeh_sani_cad",
        dataset_name="UCI Z-Alizadeh Sani CAD Dataset (Tehran, ID 412)",
        role="existing_primary",
        official_source="https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani",
        download_urls=("https://archive.ics.uci.edu/static/public/412/z+alizadeh+sani.zip",),
        license_name="CC BY 4.0",
        access_type="public_open",
        original_sample_count="303 patients (216 CAD / 87 Normal)",
        file_format="ZIP / XLSX",
        target_variable="Cath (Cad=1, Normal=0)",
        features_summary="55 demographics, symptoms, rest ECG, lab biomarkers, and TTE echo indices (EF-TTE, Region RWMA)",
        intended_model_or_use="z_alizadeh_sani_cad & external test for heart_disease_harmonized_external",
        target_dir="datasets/raw/external_validation",
        extract_zip=True,
    ),
    Phase2DatasetEntry(
        dataset_id="ptbxl_ecg_structured",
        dataset_name="PhysioNet PTB-XL v1.0.3 + PTB-XL+ v1.0.1 Uni-G Features",
        role="existing_primary",
        official_source="https://physionet.org/content/ptb-xl-plus/1.0.1/",
        download_urls=(
            "https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv",
            "https://physionet.org/files/ptb-xl-plus/1.0.1/features/unig_features.csv",
        ),
        license_name="CC BY 4.0",
        access_type="public_open",
        original_sample_count="21,799 ECG metadata rows / 21,795 matched Uni-G rows (18,868 unique patients)",
        file_format="CSV",
        target_variable="target_ecg_abnormal (NORM==0 -> 1, NORM==1 -> 0)",
        features_summary="age, sex, 23 global + 120 12-lead Uni-G measurements, 5 signal quality/pacemaker flags",
        intended_model_or_use="ecg_abnormality_ptbxl (XGBoost baseline)",
        target_dir="datasets/raw/ecg",
    ),
    Phase2DatasetEntry(
        dataset_id="uci_echocardiogram",
        dataset_name="UCI Echocardiogram Dataset (ID 38)",
        role="existing_primary",
        official_source="https://archive.ics.uci.edu/dataset/38/echocardiogram",
        download_urls=("https://archive.ics.uci.edu/static/public/38/echocardiogram.zip",),
        license_name="CC BY 4.0",
        access_type="public_open",
        original_sample_count="132 raw lines (131 parsed after line-50 quarantine; 74 labeled for alive_at_1)",
        file_format="ZIP / CSV (.data)",
        target_variable="alive_at_1 (0=did not survive 1 yr, 1=alive at 1 yr)",
        features_summary="7 baseline echo/age indices (leaky survival_months/still_alive/mult/group excluded)",
        intended_model_or_use="echo_post_mi_survival_baseline (Decision Tree exploratory)",
        target_dir="datasets/raw/echo",
        extract_zip=True,
    ),
    # --- Additional Supplementary / External / Overlap Audit Open Datasets ---
    Phase2DatasetEntry(
        dataset_id="uci_heart_failure_clinical_records",
        dataset_name="UCI Heart Failure Clinical Records (ID 519)",
        role="supplementary_open",
        official_source="https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records",
        download_urls=("https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip",),
        license_name="CC BY 4.0",
        access_type="public_open",
        original_sample_count="299 heart-failure patients",
        file_format="ZIP / CSV (heart_failure_clinical_records_dataset.csv)",
        target_variable="DEATH_EVENT (0/1 mortality during follow-up)",
        features_summary="age, anaemia, creatinine_phosphokinase, diabetes, ejection_fraction, high_blood_pressure, platelets, serum_creatinine, serum_sodium, sex, smoking, time",
        intended_model_or_use="External cardiac mortality / LVEF clinical benchmark (incompatible for pooling with UCI Echo baseline due to HF vs post-MI cohort and follow-up time column)",
        target_dir="data/raw/uci_heart_failure_519",
        extract_zip=True,
    ),
    Phase2DatasetEntry(
        dataset_id="uci_statlog_heart_overlap_audit",
        dataset_name="UCI Statlog (Heart) Dataset (ID 145)",
        role="overlap_audit_only",
        official_source="https://archive.ics.uci.edu/dataset/145/statlog+heart",
        download_urls=("https://archive.ics.uci.edu/static/public/145/statlog+heart.zip",),
        license_name="CC BY 4.0",
        access_type="public_open",
        original_sample_count="270 patients",
        file_format="ZIP / space-delimited .dat (heart.dat)",
        target_variable="absence (1) vs presence (2) of heart disease",
        features_summary="Same 13 clinical attributes as UCI Cleveland",
        intended_model_or_use="Duplicate/leakage verification ONLY — exact 270-row subset of UCI Cleveland (ID 45); MUST NEVER be merged into Cleveland/Multisite splits",
        target_dir="data/raw/uci_statlog_heart_145",
        extract_zip=True,
    ),
    Phase2DatasetEntry(
        dataset_id="physionet_ptb_diagnostic_ecg",
        dataset_name="PhysioNet PTB Diagnostic ECG Database (v1.0.0 RECORDS Index)",
        role="supplementary_open",
        official_source="https://physionet.org/content/ptbdb/1.0.0/",
        download_urls=(
            "https://physionet.org/files/ptbdb/1.0.0/RECORDS",
            "https://physionet.org/files/ptbdb/1.0.0/CONTROLS",
        ),
        license_name="ODC-BY (Open Data Commons Attribution 1.0)",
        access_type="public_open",
        original_sample_count="549 records across 290 subjects",
        file_format="WFDB RECORDS index & .hea clinical headers (15-lead 1000 Hz)",
        target_variable="Diagnostic classes (MI, cardiomyopathy, healthy controls, etc.)",
        features_summary="Subject IDs, diagnoses in .hea comments, 15-lead recordings",
        intended_model_or_use="External ECG diagnostic provenance / future waveform validation",
        target_dir="data/raw/physionet_ptbdb",
    ),
    # --- AMI vs Panic Open Datasets (in data/ami_vs_panic/) ---
    Phase2DatasetEntry(
        dataset_id="mimic_iv_ed_demo",
        dataset_name="MIMIC-IV-ED Demo v2.2 (PhysioNet)",
        role="ami_vs_panic_research",
        official_source="https://physionet.org/content/mimic-iv-ed-demo/2.2/",
        download_urls=("https://physionet.org/files/mimic-iv-ed-demo/2.2/",),
        license_name="ODbL-1.0",
        access_type="public_open",
        original_sample_count="222 ED stays across 64 unique patients (demo subset)",
        file_format="CSV.GZ (edstays, triage, vitalsign, diagnosis, medrecon, pyxis)",
        target_variable="ICD-9 (410*) / ICD-10 (I21*, I22*) AMI vs F41.0 / 300.01 strict panic",
        features_summary="ED triage vitals, pain, ESI acuity, chiefcomplaint, stay vitals, ICD diagnoses",
        intended_model_or_use="AMI vs Panic schema validation & feasibility audit (only 2 AMI, 0 strict panic stays)",
        target_dir="data/ami_vs_panic/raw/mimic_iv_ed_demo",
    ),
    Phase2DatasetEntry(
        dataset_id="impending_panic_symptoms",
        dataset_name="Impending Panic Symptoms Digital Phenotyping Dataset (Zenodo 14184111)",
        role="ami_vs_panic_research",
        official_source="https://zenodo.org/records/14184111",
        download_urls=("https://zenodo.org/api/records/14184111",),
        license_name="CC BY 4.0",
        access_type="public_open",
        original_sample_count="3,969 person-day records across 43 analyzed participants (254 DBP events)",
        file_format="Feather / XLSX (merged_df.feather + psychiatric scales)",
        target_variable="Day-Before-Panic (panic DBP binary indicator)",
        features_summary="71 longitudinal wearable HR/sleep/steps & daily psychiatric mood/anxiety features",
        intended_model_or_use="Panic symptom research audit only (incompatible for acute ED AMI pooling)",
        target_dir="data/ami_vs_panic/raw/impending_panic_symptoms",
    ),
    # --- Restricted / Credentialed Sources (Manual User Approval Required) ---
    Phase2DatasetEntry(
        dataset_id="mendeley_erbil_heart_attack",
        dataset_name="Zheen Hospital Erbil Heart Attack Dataset (Mendeley)",
        role="restricted_manual",
        official_source="https://data.mendeley.com/datasets/wmhctcrt5v/1",
        download_urls=("https://api.data.mendeley.com/datasets/wmhctcrt5v?version=1",),
        license_name="CC BY 4.0",
        access_type="public_api_probe",
        original_sample_count="1,319 encounters",
        file_format="CSV (Medicaldataset.csv)",
        target_variable="Result (binary myocardial injury via Troponin/CK-MB)",
        features_summary="Age, Gender, Heart Rate, SBP, DBP, Blood Sugar, CK-MB, Troponin",
        intended_model_or_use="External acute biomarker benchmark (API returned HTTP 401; manual browser download required)",
        target_dir="data/ami_vs_panic/raw/mendeley_erbil_heart_attack",
        automated_download_allowed=False,
    ),
    Phase2DatasetEntry(
        dataset_id="physionet_mimic_iv_ed_full",
        dataset_name="MIMIC-IV-ED v2.2 & MC-MED (PhysioNet)",
        role="restricted_manual",
        official_source="https://physionet.org/content/mimic-iv-ed/2.2/",
        download_urls=(),
        license_name="PhysioNet Credentialed Health Data License 1.5.0",
        access_type="credentialed_dua",
        original_sample_count="Large adult ED EHR & telemetry cohorts",
        file_format="CSV.GZ / WFDB",
        target_variable="ED AMI (I21*/I22*/410*) vs Panic Disorder (F41.0/300.01)",
        features_summary="Triage vitals, chiefcomplaint, serial vital signs, ICD diagnoses (+ continuous telemetry in MC-MED)",
        intended_model_or_use="Required for single-source AMI vs Panic modeling once PhysioNet CITI/ID/DUA approved",
        target_dir="data/ami_vs_panic/raw/mimic_iv_ed",
        automated_download_allowed=False,
    ),
    Phase2DatasetEntry(
        dataset_id="stanford_echonet_dynamic",
        dataset_name="Stanford AIMI EchoNet-Dynamic",
        role="restricted_manual",
        official_source="https://echonet.github.io/dynamic/",
        download_urls=(),
        license_name="Stanford AIMI Non-Commercial DUA",
        access_type="dua_restricted",
        original_sample_count="10,030 echocardiogram videos",
        file_format="AVI + FileList.csv",
        target_variable="Continuous LVEF%, ESV, EDV",
        features_summary="Apical-4-chamber echocardiogram ultrasound videos + volumetric indices",
        intended_model_or_use="Deferred LVEF assessment pending Stanford DUA & GPU storage (>7 GB)",
        target_dir="datasets/raw/echo",
        automated_download_allowed=False,
    ),
    Phase2DatasetEntry(
        dataset_id="framingham_biolincc_teaching",
        dataset_name="Framingham Heart Study Teaching Subset (NHLBI BioLINCC)",
        role="restricted_manual",
        official_source="https://biolincc.nhlbi.nih.gov/teaching/",
        download_urls=(),
        license_name="NHLBI BioLINCC Educational Teaching Dataset Terms",
        access_type="dua_restricted",
        original_sample_count="4,434 participants / 11,627 exam rows (39 attributes) or 4,240 10-yr subset",
        file_format="CSV / SAS",
        target_variable="10-year CHD / CVD / Death longitudinal outcomes",
        features_summary="Baseline & exam demographics, BP, lipids, glucose, smoking, BMI, PREVCHD/PREVMI",
        intended_model_or_use="Not used for clinical training: BioLINCC explicitly notes anonymization alterations make it unsuitable for formal clinical validation/publication, and unofficial Kaggle mirrors lack primary institutional provenance.",
        target_dir="data/external/framingham",
        automated_download_allowed=False,
    ),
)


def export_phase2_catalog() -> list[dict[str, Any]]:
    return [asdict(entry) for entry in PHASE2_DATASET_CATALOG]
