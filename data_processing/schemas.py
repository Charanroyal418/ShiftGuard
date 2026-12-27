"""Canonical dataset registry, schemas, clinical plausibility bounds, and feature mappings."""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
INTERIM_DIR = DATASETS_DIR / "interim"
PROCESSED_DIR = DATASETS_DIR / "processed"
METADATA_DIR = DATASETS_DIR / "metadata"


@dataclass(frozen=True)
class DatasetSourceSpec:
    dataset_id: str
    task: str
    name: str
    category: str
    official_source: str
    download_urls: tuple[str, ...]
    target_subdir: str
    filenames: tuple[str, ...]
    extract_zip: bool
    access_type: str  # "public_open", "public_api_probe", "credentialed_dua", "dua_restricted"
    license_name: str
    granularity: str
    automated_download_allowed: bool
    notes: str


DATASET_REGISTRY: tuple[DatasetSourceSpec, ...] = (
    DatasetSourceSpec(
        dataset_id="uci_heart_disease",
        task="A: General Heart Disease Prediction",
        name="UCI Heart Disease (ID 45: Cleveland, Hungarian, Switzerland, VA Long Beach)",
        category="heart_disease",
        official_source="https://archive.ics.uci.edu/dataset/45/heart+disease",
        download_urls=("https://archive.ics.uci.edu/static/public/45/heart+disease.zip",),
        target_subdir="heart_disease",
        filenames=("heart+disease.zip",),
        extract_zip=True,
        access_type="public_open",
        license_name="CC BY 4.0",
        granularity="patient-level (multi-site tabular)",
        automated_download_allowed=True,
        notes="4 hospital sites; standard 14-attribute processed files use '?' for missing values.",
    ),
    DatasetSourceSpec(
        dataset_id="uci_z_alizadeh_sani",
        task="E: External Validation Cohort",
        name="UCI Z-Alizadeh Sani Coronary Artery Disease Dataset (ID 412)",
        category="external_validation",
        official_source="https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani",
        download_urls=("https://archive.ics.uci.edu/static/public/412/z+alizadeh+sani.zip",),
        target_subdir="external_validation",
        filenames=("z+alizadeh+sani.zip",),
        extract_zip=True,
        access_type="public_open",
        license_name="CC BY 4.0",
        granularity="patient-level (single-hospital cohort, Tehran)",
        automated_download_allowed=True,
        notes="303 patients, 55 columns including demographics, symptoms, ECG, lab biomarkers, EF-TTE, RWMA, and Cath outcome.",
    ),
    DatasetSourceSpec(
        dataset_id="physionet_ptbxl_metadata",
        task="C: ECG Structured Clinical & Rhythm Labels",
        name="PhysioNet PTB-XL v1.0.3 (Metadata & SCP-ECG Statements)",
        category="ecg",
        official_source="https://physionet.org/content/ptb-xl/1.0.3/",
        download_urls=(
            "https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv",
            "https://physionet.org/files/ptb-xl/1.0.3/scp_statements.csv",
        ),
        target_subdir="ecg",
        filenames=("ptbxl_database.csv", "scp_statements.csv"),
        extract_zip=False,
        access_type="public_open",
        license_name="CC BY 4.0",
        granularity="ecg-record-level with patient_id grouping",
        automated_download_allowed=True,
        notes="Lightweight clinical & diagnostic metadata subset (~8 MB) omitting ~1.7 GB raw WFDB waveform archive.",
    ),
    DatasetSourceSpec(
        dataset_id="physionet_ptbxl_plus_features",
        task="C: ECG Structured Interval & Amplitude Measurements",
        name="PhysioNet PTB-XL+ v1.0.1 (Feature Descriptions & Structured ECG Features)",
        category="ecg",
        official_source="https://physionet.org/content/ptb-xl-plus/1.0.1/",
        download_urls=(
            "https://physionet.org/files/ptb-xl-plus/1.0.1/features/feature_description.csv",
            "https://physionet.org/files/ptb-xl-plus/1.0.1/features/unig_features.csv",
        ),
        target_subdir="ecg",
        filenames=("feature_description.csv", "unig_features.csv"),
        extract_zip=False,
        access_type="public_open",
        license_name="CC BY 4.0",
        granularity="ecg-record-level (keyed by ecg_id)",
        automated_download_allowed=True,
        notes="Structured PR, QRS, QT, QTc, axis, ST, and T-wave features extracted by Uni-G algorithm.",
    ),
    DatasetSourceSpec(
        dataset_id="uci_echocardiogram",
        task="D: Structured ECHO Measurements",
        name="UCI Echocardiogram Dataset (ID 38)",
        category="echo",
        official_source="https://archive.ics.uci.edu/dataset/38/echocardiogram",
        download_urls=("https://archive.ics.uci.edu/static/public/38/echocardiogram.zip",),
        target_subdir="echo",
        filenames=("echocardiogram.zip",),
        extract_zip=True,
        access_type="public_open",
        license_name="UCI Open Academic Use (CC BY 4.0)",
        granularity="patient-level post-MI survival",
        automated_download_allowed=True,
        notes="Structured 13-column tabular echo measures (fractional-shortening, epss, lvdd, wall-motion); line 50 has known malformed commas.",
    ),
    DatasetSourceSpec(
        dataset_id="mendeley_erbil_heart_attack",
        task="B/Partial: Acute Cardiac Biomarker Baseline (Troponin & CK-MB, NO Panic Labels)",
        name="Zheen Hospital Erbil Heart Attack Dataset (Mendeley DOI: 10.17632/wmhctcrt5v.1)",
        category="acute_cardiac",
        official_source="https://data.mendeley.com/datasets/wmhctcrt5v/1",
        download_urls=("https://api.data.mendeley.com/datasets/wmhctcrt5v?version=1",),
        target_subdir="acute_cardiac",
        filenames=("mendeley_wmhctcrt5v_metadata.json",),
        extract_zip=False,
        access_type="public_api_probe",
        license_name="CC BY 4.0",
        granularity="encounter-level (single-point biomarker snapshot)",
        automated_download_allowed=True,
        notes="Probes official Mendeley public API for CSV attachment. Contains Age, Gender, HR, SBP, DBP, Blood Sugar, CK-MB, Troponin, Result; NO panic labels, NO serial troponin timestamps.",
    ),
    DatasetSourceSpec(
        dataset_id="physionet_mimic_iv_ed",
        task="B: Acute Chest Pain & Serial Troponin (Blocked: Credentialed Access Required)",
        name="PhysioNet MIMIC-IV & MIMIC-IV-ED (+ MIMIC-IV-ECG)",
        category="acute_cardiac",
        official_source="https://physionet.org/content/mimic-iv-ed/2.2/",
        download_urls=(),
        target_subdir="acute_cardiac",
        filenames=(),
        extract_zip=False,
        access_type="credentialed_dua",
        license_name="PhysioNet Credentialed Health Data License 1.5.0",
        granularity="encounter-level longitudinal EHR",
        automated_download_allowed=False,
        notes="Requires CITI human-subjects training, PhysioNet credentialing approval, and signed DUA. Never auto-downloaded without user credentials.",
    ),
    DatasetSourceSpec(
        dataset_id="stanford_echonet_dynamic",
        task="D: Video/Structured LVEF ECHO (Blocked: Stanford DUA Required)",
        name="Stanford AIMI EchoNet-Dynamic",
        category="echo",
        official_source="https://echonet.github.io/dynamic/",
        download_urls=(),
        target_subdir="echo",
        filenames=(),
        extract_zip=False,
        access_type="dua_restricted",
        license_name="Stanford AIMI Non-Commercial Data Use Agreement",
        granularity="echocardiogram video + EF/ESV/EDV CSV",
        automated_download_allowed=False,
        notes="Requires user registration and acceptance of Stanford Non-Commercial DUA (>7 GB full video archive).",
    ),
)


UCI_HEART_DISEASE_COLUMNS: tuple[str, ...] = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
)

UCI_HEART_SITE_FILES: dict[str, str] = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va_long_beach": "processed.va.data",
}

UCI_ECHO_COLUMNS: tuple[str, ...] = (
    "survival_months",
    "still_alive",
    "age_at_heart_attack",
    "pericardial_effusion",
    "fractional_shortening",
    "epss",
    "lvdd",
    "wall_motion_score",
    "wall_motion_index",
    "mult",
    "name",
    "group",
    "alive_at_1",
)


@dataclass(frozen=True)
class ClinicalRange:
    column: str
    min_plausible: float
    max_plausible: float
    zero_is_invalid: bool
    unit: str


UCI_HEART_CLINICAL_RANGES: tuple[ClinicalRange, ...] = (
    ClinicalRange("age", 18.0, 110.0, True, "years"),
    ClinicalRange("trestbps", 60.0, 260.0, True, "mmHg"),
    ClinicalRange("chol", 70.0, 700.0, True, "mg/dL"),
    ClinicalRange("thalach", 40.0, 230.0, True, "bpm"),
    ClinicalRange("oldpeak", 0.0, 10.0, False, "mm (ST depression)"),
)


# Explicitly documented cross-cohort mapping between UCI Heart Disease (Task A) and Z-Alizadeh Sani (Task E).
# Features without direct equivalence (e.g., ca, thal, slope, oldpeak, thalach) are NOT fabricated.
UCI_TO_ZALIZADEH_HARMONIZED_FEATURES: Sequence[str] = (
    "age",
    "sex",
    "trestbps",
    "fbs_gt_120",
    "restecg_abnormal",
    "exertional_chest_pain",
    "target_cad",
)
