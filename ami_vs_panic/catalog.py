"""Official dataset registry, ICD/label definitions, and clinical feature schemas for AMI vs. Panic research."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AmiPanicDatasetSpec:
    dataset_id: str
    name: str
    source_platform: str
    official_url: str
    doi: str | None
    license_name: str
    access_type: str  # "public_open" | "public_api_probe" | "credentialed_dua"
    automated_download_allowed: bool
    target_subdir: str
    clinical_setting: str
    sampling_unit: str
    expected_cohort_summary: str
    ami_label_support: str
    panic_label_support: str
    manual_access_steps: tuple[str, ...] = ()


AMI_PANIC_DATASET_CATALOG: tuple[AmiPanicDatasetSpec, ...] = (
    AmiPanicDatasetSpec(
        dataset_id="mimic_iv_ed_demo",
        name="MIMIC-IV-ED Demo v2.2",
        source_platform="PhysioNet",
        official_url="https://physionet.org/content/mimic-iv-ed-demo/2.2/",
        doi="10.13026/jzz5-vs76",
        license_name="Open Data Commons Open Database License v1.0 (ODbL-1.0)",
        access_type="public_open",
        automated_download_allowed=True,
        target_subdir="mimic_iv_ed_demo",
        clinical_setting="Emergency Department (Beth Israel Deaconess Medical Center subset)",
        sampling_unit="ED stay (stay_id) linked to patient (subject_id)",
        expected_cohort_summary="100 patients (~222 ED stays); relational schema matching full MIMIC-IV-ED.",
        ami_label_support="ICD-9 (410*) and ICD-10 (I21*, I22*) discharge codes (very few demo stays expected).",
        panic_label_support="ICD-10 F41.0 / ICD-9 300.01 (and separate unspecified anxiety F41.9/300.00 audit).",
    ),
    AmiPanicDatasetSpec(
        dataset_id="impending_panic_symptoms",
        name="Impending Panic Symptoms Digital Phenotyping Dataset",
        source_platform="Zenodo (Korea University / Scientific Data 2024)",
        official_url="https://zenodo.org/records/14184111",
        doi="10.5281/zenodo.14184111",
        license_name="Creative Commons Attribution 4.0 International (CC BY 4.0)",
        access_type="public_open",
        automated_download_allowed=True,
        target_subdir="impending_panic_symptoms",
        clinical_setting="Outpatient psychiatric mood/anxiety clinic longitudinal monitoring",
        sampling_unit="Person-day longitudinal record (3,969 rows across 43 analyzed participants)",
        expected_cohort_summary="50 recruited / 43 analyzed participants; 254 Day-Before-Panic (DBP) events; ~71 features.",
        ami_label_support="None (outpatient psychiatric study; no acute coronary syndrome or cardiac troponin testing).",
        panic_label_support="Prospective panic diary & Day-Before-Panic (DBP) labels + BSQ/ACQ/PHQ-9 scales (not acute ED triage).",
    ),
    AmiPanicDatasetSpec(
        dataset_id="mendeley_erbil_heart_attack",
        name="Zheen Hospital Erbil Heart Attack Dataset",
        source_platform="Mendeley Data",
        official_url="https://data.mendeley.com/datasets/wmhctcrt5v/1",
        doi="10.17632/wmhctcrt5v.1",
        license_name="Creative Commons Attribution 4.0 International (CC BY 4.0)",
        access_type="public_api_probe",
        automated_download_allowed=True,
        target_subdir="mendeley_erbil_heart_attack",
        clinical_setting="Cardiac emergency/clinic biomarker snapshot (Erbil, Iraq)",
        sampling_unit="Single clinical encounter (1,319 rows, 9 columns)",
        expected_cohort_summary="1,319 encounters with Age, Gender, HR, SBP, DBP, Blood Sugar, CK-MB, Troponin, Result.",
        ami_label_support="Binary Troponin/CK-MB-backed Result (positive/negative myocardial injury).",
        panic_label_support="None (negative biomarker rows are non-MI cardiac/other cases, NOT confirmed panic attacks).",
        manual_access_steps=(
            "If Mendeley API returns HTTP 401/forbidden, download Medicaldataset.csv manually from the official CC BY 4.0 page into data/ami_vs_panic/raw/mendeley_erbil_heart_attack/.",
        ),
    ),
    AmiPanicDatasetSpec(
        dataset_id="mimic_iv_ed_full",
        name="MIMIC-IV-ED v2.2 (Full Credentialed Release)",
        source_platform="PhysioNet",
        official_url="https://physionet.org/content/mimic-iv-ed/2.2/",
        doi="10.13026/5ntk-7880",
        license_name="PhysioNet Credentialed Health Data License 1.5.0",
        access_type="credentialed_dua",
        automated_download_allowed=False,
        target_subdir="mimic_iv_ed",
        clinical_setting="Emergency Department EHR (Beth Israel Deaconess Medical Center)",
        sampling_unit="ED stay (stay_id) linked to patient (subject_id)",
        expected_cohort_summary="Large-scale adult ED stays with triage vitals, chiefcomplaint, acuity, and ICD-9/ICD-10 codes.",
        ami_label_support="ICD-9 410* and ICD-10 I21*/I22* discharge diagnoses (optionally linkable to MIMIC-IV labs/ECG).",
        panic_label_support="ICD-10 F41.0 / ICD-9 300.01 panic disorder diagnoses captured in the exact same ED setting.",
        manual_access_steps=(
            "Create and verify a PhysioNet account at https://physionet.org/.",
            "Complete CITI Program human-subjects training (Data or Specimens Only Research) and upload certificate.",
            "Complete government-ID verification on PhysioNet.",
            "Sign the PhysioNet Credentialed Health Data Use Agreement for MIMIC-IV-ED v2.2.",
            "Download edstays.csv.gz, triage.csv.gz, vitalsign.csv.gz, and diagnosis.csv.gz into data/ami_vs_panic/raw/mimic_iv_ed/.",
        ),
    ),
    AmiPanicDatasetSpec(
        dataset_id="mc_med_physionet",
        name="MC-MED (Multimodal Clinical Monitoring in the Emergency Department)",
        source_platform="PhysioNet",
        official_url="https://physionet.org/content/mc-med/",
        doi=None,
        license_name="PhysioNet Credentialed Health Data License 1.5.0",
        access_type="credentialed_dua",
        automated_download_allowed=False,
        target_subdir="mc_med",
        clinical_setting="Adult Emergency Department with continuous telemetry & EHR",
        sampling_unit="ED visit with paired ECG/PPG/respiration waveforms and diagnoses",
        expected_cohort_summary="Multimodal ED waveforms (ECG, PPG, respiration) plus clinical records.",
        ami_label_support="ED clinical diagnoses alongside continuous physiological waveforms.",
        panic_label_support="ED psychiatric/anxiety diagnoses in the same clinical setting.",
        manual_access_steps=(
            "Requires approved PhysioNet credentialing, CITI training, ID verification, and signed MC-MED DUA.",
            "Never downloaded automatically without user authorization.",
        ),
    ),
)


# Confirmed Acute Myocardial Infarction (dot-stripped as stored in MIMIC diagnosis.csv)
AMI_ICD10_PREFIXES: tuple[str, ...] = ("I21", "I22")
AMI_ICD9_PREFIXES: tuple[str, ...] = ("410",)

# Strict Panic Attack / Panic Disorder vs. Broader Anxiety / Chest Pain (kept distinct!)
PANIC_STRICT_ICD10_PREFIXES: tuple[str, ...] = ("F410",)
PANIC_STRICT_ICD9_PREFIXES: tuple[str, ...] = ("30001",)
ANXIETY_BROAD_ICD10_PREFIXES: tuple[str, ...] = ("F411", "F418", "F419")
ANXIETY_BROAD_ICD9_PREFIXES: tuple[str, ...] = ("30000", "30002", "30009")

CHEST_PAIN_COMPLAINT_TERMS: tuple[str, ...] = (
    "chest pain",
    "chest tightness",
    "chest pressure",
    "cp",
    "angina",
    "palpitation",
    "shortness of breath",
    "sob",
    "dyspnea",
)

CLINICAL_FEATURE_INVENTORY: list[dict[str, Any]] = [
    {
        "feature_name": "heartrate",
        "display_name": "Heart Rate (Triage & Serial)",
        "unit": "bpm",
        "mimic_iv_ed": "Available (triage.heartrate, vitalsign.heartrate)",
        "impending_panic_zenodo": "Available (wearable Lifelog-Heart rate / daily HR stats)",
        "mendeley_erbil": "Available (impulse / HR snapshot)",
        "comparability_note": "Both AMI and panic cause tachycardia; resting wearable HR in outpatient daily life differs from acute ED triage HR.",
    },
    {
        "feature_name": "sbp_dbp",
        "display_name": "Blood Pressure (SBP / DBP)",
        "unit": "mmHg",
        "mimic_iv_ed": "Available (triage.sbp, triage.dbp, vitalsign.sbp/dbp)",
        "impending_panic_zenodo": "Not available",
        "mendeley_erbil": "Available (Pressure high / low)",
        "comparability_note": "Hypotension/shock favors urgent cardiac compromise; hypertension occurs in both panic surges and angina.",
    },
    {
        "feature_name": "resprate_o2sat_temp",
        "display_name": "Respiratory Rate, SpO2 & Temperature",
        "unit": "breaths/min, %, °F/°C",
        "mimic_iv_ed": "Available (triage & vitalsign)",
        "impending_panic_zenodo": "Partial sleep/step context (no clinical SpO2/temp triage)",
        "mendeley_erbil": "Not available",
        "comparability_note": "Hypoxemia (low SpO2) is a vital ED red flag absent from psychiatric diary cohorts.",
    },
    {
        "feature_name": "chiefcomplaint_acuity_pain",
        "display_name": "Chief Complaint, Pain Score & ESI Acuity",
        "unit": "text / 0-10 / 1-5",
        "mimic_iv_ed": "Available (triage.chiefcomplaint, pain, acuity)",
        "impending_panic_zenodo": "Not available as ED triage (has daily anxiety/panic/mood self-ratings)",
        "mendeley_erbil": "Not available",
        "comparability_note": "Semantic gap: ED triage acuity cannot be equated to daily outpatient app self-reports.",
    },
    {
        "feature_name": "troponin_ckmb",
        "display_name": "Cardiac Biomarkers (Troponin & CK-MB)",
        "unit": "ng/mL",
        "mimic_iv_ed": "Requires linkage to MIMIC-IV hosp.labevents (not inside standalone ED tables)",
        "impending_panic_zenodo": "Not available",
        "mendeley_erbil": "Available (single-point CK-MB & Troponin)",
        "comparability_note": "Serial troponin is essential to rule out NSTEMI; missing in panic cohorts so biomarker-based cross-cohort training leaks collection source.",
    },
    {
        "feature_name": "psychological_scales",
        "display_name": "Psychiatric & Somatic Symptom Scales (BSQ, ACQ, PHQ-9)",
        "unit": "questionnaire scores",
        "mimic_iv_ed": "Not available in structured triage tables",
        "impending_panic_zenodo": "Available (10BSQ, 11ACQ, PHQ-9, CTQ, BRIAN)",
        "mendeley_erbil": "Not available",
        "comparability_note": "Present only in Impending Panic cohort; creates 100% structured missingness shift if pooled with ED data.",
    },
]


def export_catalog() -> list[dict[str, Any]]:
    return [asdict(spec) for spec in AMI_PANIC_DATASET_CATALOG]
