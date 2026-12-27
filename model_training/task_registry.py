"""Phase 4 prediction task registry explicitly separating supported, deferred, and blocked tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BlockedTaskError(RuntimeError):
    """Raised when attempting to train a clinically unsupported or access-blocked task."""


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    task_name: str
    clinical_objective: str
    dataset_source: str
    input_modality: str
    target_description: str
    classification_type: str  # "binary" | "multiclass" | "blocked" | "deferred"
    status: str  # "supported" | "exploratory_low_sample" | "deferred" | "blocked_clinical_data_required"
    model_ready_subdir: str | None
    patient_group_source: str | None
    supported_models: tuple[str, ...]
    selection_metric: str
    external_validation_available: bool
    limitations: tuple[str, ...]
    blocker_details: str = ""


TASK_REGISTRY: tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id="heart_disease_cleveland",
        task_name="Chronic Coronary Artery Disease Classification (UCI Cleveland)",
        clinical_objective=(
            "Classify presence of angiographically significant chronic coronary artery disease "
            "(num > 0; >=50% luminal narrowing) from structured outpatient/stress clinical variables. "
            "NOT acute heart attack (AMI) prediction."
        ),
        dataset_source="UCI Heart Disease ID 45 — Cleveland Cohort (n=303)",
        input_modality="tabular_clinical",
        target_description="0 = no significant CAD (<50% narrowing); 1 = angiographic CAD (num 1-4)",
        classification_type="binary",
        status="supported",
        model_ready_subdir="uci_heart_cleveland",
        patient_group_source=None,
        supported_models=(
            "dummy",
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "svm_rbf",
            "gradient_boosting",
            "xgboost",
        ),
        selection_metric="roc_auc",
        external_validation_available=False,
        limitations=(
            "Small sample size (train=212, val=45, test=46) increases test variance.",
            "Referral angiography population; not representative of undifferentiated ED chest pain or acute AMI.",
        ),
    ),
    TaskSpec(
        task_id="heart_disease_multisite",
        task_name="Multi-Site Chronic CAD Classification (UCI 4 Hospitals)",
        clinical_objective=(
            "Classify chronic angiographic CAD across pooled Cleveland, Hungarian, Switzerland, and "
            "VA Long Beach hospital cohorts under cross-center missingness and population heterogeneity."
        ),
        dataset_source="UCI Heart Disease ID 45 — 4 Sites Combined (n=920)",
        input_modality="tabular_clinical_multisite",
        target_description="0 = no significant CAD; 1 = angiographic CAD (num > 0)",
        classification_type="binary",
        status="supported",
        model_ready_subdir="uci_heart_multisite",
        patient_group_source=None,
        supported_models=(
            "dummy",
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "svm_rbf",
            "gradient_boosting",
            "xgboost",
        ),
        selection_metric="roc_auc",
        external_validation_available=False,
        limitations=(
            "Missingness mechanisms correlate with site (Switzerland lacks cholesterol; Hungary/VA lack ca/thal).",
            "MissingIndicator features may partially capture site-specific clinical ordering patterns.",
        ),
    ),
    TaskSpec(
        task_id="heart_disease_harmonized_external",
        task_name="Cross-Cohort Harmonized CAD + Independent External Validation",
        clinical_objective=(
            "Train solely on harmonized non-invasive variables overlapping between UCI Heart Disease (4 sites) "
            "and Z-Alizadeh Sani (Tehran), then evaluate generalizability on the held-out independent Tehran cohort."
        ),
        dataset_source="UCI Heart Disease ID 45 (n=920) -> External: UCI Z-Alizadeh Sani ID 412 (n=303)",
        input_modality="tabular_harmonized",
        target_description="0 = no significant CAD (<50%); 1 = angiographic CAD (>=50% stenosis)",
        classification_type="binary",
        status="supported",
        model_ready_subdir="uci_harmonized_cross_cohort",
        patient_group_source=None,
        supported_models=(
            "dummy",
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "svm_rbf",
            "gradient_boosting",
            "xgboost",
        ),
        selection_metric="roc_auc",
        external_validation_available=True,
        limitations=(
            "Restricted to 5 harmonized non-invasive variables (age, sex, trestbps, fbs>120, exertional/exercise angina).",
            "Excludes stress ECG slope/oldpeak and thallium/fluoroscopy unavailable in Z-Alizadeh Sani.",
        ),
    ),
    TaskSpec(
        task_id="z_alizadeh_sani_cad",
        task_name="Comprehensive CAD Classification (Z-Alizadeh Sani Tehran Cohort)",
        clinical_objective=(
            "Classify angiographic CAD using rich demographics, symptoms, rest ECG, lipid/blood biomarkers, "
            "and TTE echo features (EF-TTE, RWMA) in an independent single-center hospital cohort."
        ),
        dataset_source="UCI Z-Alizadeh Sani ID 412 (n=303)",
        input_modality="tabular_clinical_lab_echo",
        target_description="0 = Normal (<50% narrowing, n=87); 1 = Cad (>=50% narrowing, n=216)",
        classification_type="binary",
        status="supported",
        model_ready_subdir="z_alizadeh_sani_standalone",
        patient_group_source=None,
        supported_models=(
            "dummy",
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "svm_rbf",
            "gradient_boosting",
            "xgboost",
        ),
        selection_metric="roc_auc",
        external_validation_available=False,
        limitations=(
            "Single-hospital cohort (n=303; test=46) with 71.3% CAD prevalence; moderate class imbalance.",
            "82 transformed features vs 212 training records requires regularization/CV restraint to prevent overfitting.",
        ),
    ),
    TaskSpec(
        task_id="ecg_abnormality_ptbxl",
        task_name="12-Lead ECG Abnormality Screening (PTB-XL + Uni-G Intervals)",
        clinical_objective=(
            "Distinguish normal resting 12-lead ECGs (NORM) from abnormal electrocardiographic statements "
            "(MI, STTC, CD, HYP) using structured Uni-G intervals, frontal axes, and 12-lead ST/T measurements "
            "under strict patient-disjoint folds."
        ),
        dataset_source="PhysioNet PTB-XL v1.0.3 + PTB-XL+ v1.0.1 (n=21,795 ECGs / 18,868 matched patients)",
        input_modality="structured_ecg_measurements",
        target_description="0 = NORM resting ECG statement; 1 = ABNORMAL_ECG statement",
        classification_type="binary",
        status="supported",
        model_ready_subdir="ptbxl_ecg_structured",
        patient_group_source="datasets/processed/ptbxl_structured_metadata.csv",
        supported_models=(
            "dummy",
            "logistic_regression",
            "random_forest",
            "linear_svc_calibrated",
            "hist_gradient_boosting",
            "xgboost",
        ),
        selection_metric="roc_auc",
        external_validation_available=False,
        limitations=(
            "Uses extracted Uni-G structured ECG measurements because 1.7 GB raw WFDB waveforms were not downloaded.",
            "Resting ECG abnormality screening cannot independently rule in/out acute NSTEMI without serial troponin.",
        ),
    ),
    TaskSpec(
        task_id="echo_post_mi_survival_baseline",
        task_name="Exploratory Post-MI 1-Year Survival (UCI Echocardiogram Baseline)",
        clinical_objective=(
            "Exploratory tabular benchmark predicting 1-year survival post myocardial infarction from baseline "
            "M-mode/2D echo indices (fractional shortening, EPSS, LVDD, wall motion index) after excluding outcome leakage."
        ),
        dataset_source="UCI Echocardiogram ID 38 (n=74 labeled records after line-50 quarantine)",
        input_modality="tabular_echo_measurements",
        target_description="0 = did not survive 1 year (n=50); 1 = alive at 1 year (n=24)",
        classification_type="binary",
        status="exploratory_low_sample",
        model_ready_subdir="uci_echocardiogram_baseline",
        patient_group_source=None,
        supported_models=(
            "dummy",
            "logistic_regression",
            "decision_tree",
            "random_forest",
        ),
        selection_metric="roc_auc",
        external_validation_available=False,
        limitations=(
            "Very small labeled sample (train=51, val=11, test=12) causes high evaluation variance.",
            "Lacks modern echocardiographic LVEF%, chamber volumes, and Doppler valve measurements.",
        ),
    ),
    TaskSpec(
        task_id="echonet_dynamic_lvef",
        task_name="Echocardiogram Video / LVEF Assessment (Stanford EchoNet-Dynamic)",
        clinical_objective="Predict LVEF and chamber function from apical-4-chamber echocardiogram videos.",
        dataset_source="Stanford AIMI EchoNet-Dynamic",
        input_modality="echocardiogram_video",
        target_description="Continuous LVEF%, ESV, EDV",
        classification_type="deferred",
        status="deferred",
        model_ready_subdir=None,
        patient_group_source=None,
        supported_models=(),
        selection_metric="",
        external_validation_available=False,
        limitations=("Requires Stanford Non-Commercial DUA acceptance and >7 GB storage.",),
        blocker_details="Deferred pending Stanford AIMI DUA approval and video archive acquisition.",
    ),
    TaskSpec(
        task_id="acute_mi_vs_panic_attack",
        task_name="Acute Myocardial Infarction vs. Panic Attack Differentiation",
        clinical_objective="Differentiate acute MI, clinically confirmed panic attack, co-occurring cases, and other chest-pain causes in ED triage.",
        dataset_source="None available (MIMIC-IV-ED credentialed; Mendeley Erbil lacks panic labels)",
        input_modality="multimodal_ed_acute",
        target_description="Clinically adjudicated AMI vs. Panic Attack vs. Other/Uncertain",
        classification_type="blocked",
        status="blocked_clinical_data_required",
        model_ready_subdir=None,
        patient_group_source=None,
        supported_models=(),
        selection_metric="",
        external_validation_available=False,
        limitations=(
            "No accessible dataset pairs clinically adjudicated AMI outcomes with clinically adjudicated panic disorder outcomes.",
            "Missing serial high-sensitivity troponin trajectories, symptom onset timing, and clinical psychiatric/ED chart adjudication.",
        ),
        blocker_details=(
            "BLOCKED — CLINICAL DATA REQUIRED. ShiftGuard refuses to relabel non-CAD patients as panic attacks, "
            "substitute chronic CAD for acute AMI, or fabricate clinical labels. Requires IRB-approved acute ED registry."
        ),
    ),
)


def get_task_registry_map() -> dict[str, TaskSpec]:
    return {spec.task_id: spec for spec in TASK_REGISTRY}


def get_task_spec(task_id: str) -> TaskSpec:
    reg = get_task_registry_map()
    if task_id not in reg:
        raise KeyError(f"Unknown task_id '{task_id}'. Available: {sorted(reg.keys())}")
    return reg[task_id]


def list_supported_task_ids(include_exploratory: bool = True) -> list[str]:
    allowed = {"supported", "exploratory_low_sample"} if include_exploratory else {"supported"}
    return [t.task_id for t in TASK_REGISTRY if t.status in allowed]


def export_task_registry() -> list[dict[str, Any]]:
    return [asdict(spec) for spec in TASK_REGISTRY]
