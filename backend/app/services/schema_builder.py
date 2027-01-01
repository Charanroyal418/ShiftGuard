"""Read-only builders exposing Phase 3 schemas, Phase 4-5 performance reports, and Phase 6 XAI summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from reliability_experiments.inference import TaskReliabilityArtifacts


PROJECT_ROOT = Path(__file__).resolve().parents[3]

_GROUP_MAP = {
    "age": "demographics",
    "Age": "demographics",
    "age_at_heart_attack": "demographics",
    "sex": "demographics",
    "Sex": "demographics",
    "Weight": "demographics",
    "Length": "demographics",
    "BMI": "demographics",
    "Obesity": "demographics",
    "cp": "symptoms",
    "exang": "symptoms",
    "exertional_or_exercise_angina": "symptoms",
    "Typical Chest Pain": "symptoms",
    "Dyspnea": "symptoms",
    "Function Class": "symptoms",
    "Atypical": "symptoms",
    "Nonanginal": "symptoms",
    "Exertional CP": "symptoms",
    "LowTH Ang": "symptoms",
    "trestbps": "clinical_measurements",
    "BP": "clinical_measurements",
    "PR": "clinical_measurements",
    "thalach": "clinical_measurements",
    "oldpeak": "clinical_measurements",
    "slope": "clinical_measurements",
    "Edema": "clinical_measurements",
    "Weak Peripheral Pulse": "clinical_measurements",
    "Lung rales": "clinical_measurements",
    "Systolic Murmur": "clinical_measurements",
    "Diastolic Murmur": "clinical_measurements",
    "DM": "medical_history",
    "HTN": "medical_history",
    "Current Smoker": "medical_history",
    "EX-Smoker": "medical_history",
    "FH": "medical_history",
    "CRF": "medical_history",
    "CVA": "medical_history",
    "Airway disease": "medical_history",
    "Thyroid Disease": "medical_history",
    "CHF": "medical_history",
    "DLP": "medical_history",
    "chol": "laboratory_measurements",
    "fbs": "laboratory_measurements",
    "fbs_gt_120": "laboratory_measurements",
    "FBS": "laboratory_measurements",
    "CR": "laboratory_measurements",
    "TG": "laboratory_measurements",
    "LDL": "laboratory_measurements",
    "HDL": "laboratory_measurements",
    "BUN": "laboratory_measurements",
    "ESR": "laboratory_measurements",
    "HB": "laboratory_measurements",
    "K": "laboratory_measurements",
    "Na": "laboratory_measurements",
    "WBC": "laboratory_measurements",
    "Lymph": "laboratory_measurements",
    "Neut": "laboratory_measurements",
    "PLT": "laboratory_measurements",
}

_KNOWN_OPTIONS: dict[str, list[dict[str, Any]]] = {
    "sex": [{"value": 1.0, "label": "1 — Male"}, {"value": 0.0, "label": "0 — Female"}],
    "cp": [
        {"value": 1.0, "label": "1 — Typical angina"},
        {"value": 2.0, "label": "2 — Atypical angina"},
        {"value": 3.0, "label": "3 — Non-anginal pain"},
        {"value": 4.0, "label": "4 — Asymptomatic"},
    ],
    "fbs": [{"value": 0.0, "label": "0 — <= 120 mg/dL"}, {"value": 1.0, "label": "1 — > 120 mg/dL"}],
    "fbs_gt_120": [{"value": 0.0, "label": "0 — <= 120 mg/dL"}, {"value": 1.0, "label": "1 — > 120 mg/dL"}],
    "restecg": [
        {"value": 0.0, "label": "0 — Normal"},
        {"value": 1.0, "label": "1 — ST-T wave abnormality"},
        {"value": 2.0, "label": "2 — LV hypertrophy (Estes)"},
    ],
    "exang": [{"value": 0.0, "label": "0 — No"}, {"value": 1.0, "label": "1 — Yes"}],
    "exertional_or_exercise_angina": [{"value": 0.0, "label": "0 — No"}, {"value": 1.0, "label": "1 — Yes"}],
    "slope": [
        {"value": 1.0, "label": "1 — Upsloping"},
        {"value": 2.0, "label": "2 — Flat"},
        {"value": 3.0, "label": "3 — Downsloping"},
    ],
    "thal": [
        {"value": 3.0, "label": "3 — Normal"},
        {"value": 6.0, "label": "6 — Fixed defect"},
        {"value": 7.0, "label": "7 — Reversible defect"},
    ],
    "pericardial_effusion": [{"value": 0.0, "label": "0 — Absent"}, {"value": 1.0, "label": "1 — Present"}],
}

_BOUNDS: dict[str, tuple[float, float]] = {
    "age": (18.0, 110.0),
    "Age": (18.0, 110.0),
    "age_at_heart_attack": (18.0, 110.0),
    "trestbps": (50.0, 260.0),
    "BP": (50.0, 260.0),
    "chol": (50.0, 700.0),
    "thalach": (40.0, 230.0),
    "oldpeak": (0.0, 10.0),
    "ca": (0.0, 4.0),
    "fractional_shortening": (0.0, 1.0),
    "epss": (0.0, 40.0),
    "lvdd": (1.0, 12.0),
    "wall_motion_score": (1.0, 40.0),
    "wall_motion_index": (0.5, 4.0),
}

_FRIENDLY_LABELS: dict[str, str] = {
    "age": "Patient Age",
    "Age": "Patient Age",
    "age_at_heart_attack": "Age at Acute Heart Attack",
    "sex": "Biological Sex",
    "Sex": "Biological Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "BP": "Resting Blood Pressure",
    "chol": "Serum Cholesterol",
    "fbs": "Fasting Blood Sugar (> 120 mg/dL)",
    "fbs_gt_120": "Fasting Blood Sugar (> 120 mg/dL)",
    "restecg": "Resting ECG Findings",
    "thalach": "Maximum Heart Rate Achieved (Exercise Stress Test)",
    "exang": "Exercise-Induced Angina",
    "exertional_or_exercise_angina": "Exertional / Exercise-Induced Angina",
    "oldpeak": "Exercise ST Depression (Oldpeak)",
    "slope": "Peak Exercise ST Segment Slope",
    "ca": "Major Vessels Colored by Fluoroscopy",
    "thal": "Thalassemia Stress Test Result",
    "PR": "Resting Pulse Rate (Manual Clinical Entry)",
    "EF-TTE": "Ejection Fraction (Transthoracic Echo)",
    "Region RWMA": "Regional Wall Motion Abnormality",
    "fractional_shortening": "LV Fractional Shortening (Echo)",
    "epss": "E-Point Septal Separation (EPSS)",
    "lvdd": "LV End-Diastolic Dimension (LVDD)",
    "wall_motion_score": "Wall Motion Score",
    "wall_motion_index": "Wall Motion Index",
    "pericardial_effusion": "Pericardial Effusion",
}

_FRIENDLY_DESCRIPTIONS: dict[str, str] = {
    "trestbps": "Manually entered resting systolic blood pressure on hospital admission (mmHg, not a live sensor reading).",
    "BP": "Manually entered resting systolic blood pressure (mmHg, not a live sensor reading).",
    "thalach": "Peak heart rate achieved during a structured exercise stress test (bpm, NOT real-time continuous heart-rate monitoring).",
    "chol": "Manually entered serum total cholesterol measurement (mg/dL).",
    "exang": "Exercise-induced angina observed during stress testing (1 = Yes, 0 = No).",
    "oldpeak": "ST segment depression induced by exercise relative to rest (mm).",
}

_SYNTHETIC_EXAMPLES: dict[str, dict[str, Any]] = {
    "heart_disease_cleveland": {
        "age": 61.0, "sex": 1.0, "cp": 4.0, "trestbps": 144.0, "chol": 254.0,
        "fbs": 0.0, "restecg": 2.0, "thalach": 118.0, "exang": 1.0, "oldpeak": 2.2,
        "slope": 2.0, "ca": 2.0, "thal": 7.0,
    },
    "heart_disease_multisite": {
        "age": 58.0, "sex": 1.0, "cp": 4.0, "trestbps": 140.0, "chol": 240.0,
        "fbs": 0.0, "restecg": 0.0, "thalach": 120.0, "exang": 1.0, "oldpeak": 1.8,
        "slope": 2.0, "ca": None, "thal": None,
    },
    "heart_disease_harmonized_external": {
        "age": 60.0, "trestbps": 142.0, "sex": 1.0, "fbs_gt_120": 0.0, "exertional_or_exercise_angina": 1.0,
    },
    "echo_post_mi_survival_baseline": {
        "age_at_heart_attack": 64.0, "fractional_shortening": 0.22, "epss": 14.0,
        "lvdd": 4.8, "wall_motion_score": 16.0, "wall_motion_index": 1.45, "pericardial_effusion": 0.0,
    },
}


def _load_dict_lookup(dict_path: Path | None = None) -> dict[str, dict[str, str]]:
    p = dict_path or (PROJECT_ROOT / "datasets" / "metadata" / "feature_dictionary.csv")
    out: dict[str, dict[str, str]] = {}
    if not p.is_file():
        return out
    with p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fname = (row.get("feature_name") or "").strip()
            if fname and fname not in out:
                out[fname] = {
                    "unit": (row.get("unit") or "").strip(),
                    "description": (row.get("clinical_meaning") or "").strip(),
                    "data_type": (row.get("data_type") or "").strip(),
                }
    return out


def build_model_input_schema(arts: TaskReliabilityArtifacts) -> dict[str, Any]:
    """Derive exact typed frontend form schema from the fitted ColumnTransformer and feature dictionary."""
    bundle = arts.model_bundle
    ct = bundle.preprocessor.named_steps.get("column_transformer")
    cat_cols: set[str] = set()
    cat_choices: dict[str, list[Any]] = {}

    if ct is not None:
        num_medians: dict[str, float] = {}
        for name, trans, cols in ct.transformers_:
            if name == "num" and hasattr(trans, "named_steps"):
                imp = trans.named_steps.get("imputer")
                stats = getattr(imp, "statistics_", None) if imp is not None else None
                if stats is not None:
                    for col, med in zip(cols, stats):
                        try:
                            num_medians[col] = round(float(med), 4)
                        except (TypeError, ValueError):
                            pass
            elif name == "cat":
                cat_cols.update(cols)
                ohe = trans.named_steps.get("encoder") if hasattr(trans, "named_steps") else None
                if ohe is not None and hasattr(ohe, "categories_"):
                    for col, cats in zip(cols, ohe.categories_):
                        cleaned = [c for c in cats.tolist() if str(c) != "MISSING"]
                        cat_choices[col] = cleaned
    else:
        num_medians = {}

    dict_lookup = _load_dict_lookup()
    fields: list[dict[str, Any]] = []
    synthetic_fallback: dict[str, Any] = {}

    for col in bundle.raw_input_columns:
        meta = dict_lookup.get(col, {})
        is_cat = col in cat_cols or col in _KNOWN_OPTIONS
        dtype = "categorical" if is_cat else ("integer" if col in {"ca", "Region RWMA", "Function Class"} else "float")
        group = _GROUP_MAP.get(col, "ecg_echo_features" if ("ptbxl" in arts.task_id or "echo" in arts.task_id or col in {"EF-TTE", "Region RWMA", "Q Wave", "St Elevation", "St Depression", "Tinversion", "LVH", "Poor R Progression", "BBB", "VHD"}) else "clinical_measurements")

        options = _KNOWN_OPTIONS.get(col)
        if not options and col in cat_choices:
            options = [{"value": v, "label": str(v)} for v in cat_choices[col]]

        lo, hi = _BOUNDS.get(col, (None, None))
        label = _FRIENDLY_LABELS.get(col, col.replace("_", " ").title())
        desc = _FRIENDLY_DESCRIPTIONS.get(col) or meta.get("description") or f"Manually entered clinical parameter '{col}'"
        fields.append(
            {
                "name": col,
                "label": label,
                "group": group,
                "data_type": dtype,
                "unit": meta.get("unit") or ("category" if is_cat else "numeric"),
                "description": desc,
                "required_for_low_missingness": True,
                "allow_null": True,
                "min_value": lo,
                "max_value": hi,
                "options": options,
            }
        )
        if options:
            synthetic_fallback[col] = options[0]["value"]
        elif col in num_medians:
            synthetic_fallback[col] = num_medians[col]
        elif lo is not None and hi is not None:
            synthetic_fallback[col] = round((lo + hi) * 0.45, 2)
        else:
            synthetic_fallback[col] = 0.0

    # Customize readable synthetic example for Z-Alizadeh or PTB-XL if not in static table
    example = _SYNTHETIC_EXAMPLES.get(arts.task_id)
    if example is None:
        example = synthetic_fallback
        if arts.task_id == "z_alizadeh_sani_cad":
            example = {
                **synthetic_fallback,
                "Age": 58.0, "Weight": 76.0, "Length": 170.0, "Sex": "Male", "BMI": 26.3,
                "BP": 140.0, "PR": 78.0, "Typical Chest Pain": 1.0, "EF-TTE": 45.0, "Region RWMA": 2.0,
                "FBS": 110.0, "TG": 165.0, "LDL": 130.0, "HDL": 42.0, "ESR": 22.0, "HB": 13.8,
            }
        elif arts.task_id == "ecg_abnormality_ptbxl":
            example = {**synthetic_fallback, "age": 62.0, "HR__Global": 76.0, "PR_Int_Global": 168.0, "QRS_Dur_Global": 102.0, "QT_IntBazett_Global": 428.0}

    return {
        "task_id": arts.task_id,
        "model_name": bundle.model_name,
        "model_version": bundle.model_version,
        "max_missing_fraction_allowed": arts.policy.get("max_missing_fraction_allowed", 0.35),
        "field_count": len(fields),
        "fields": fields,
        "synthetic_example_case": {
            "label": "Synthetic Research Test Fixture (NOT a real patient record)",
            "features": example,
        },
    }


def load_model_performance_report(task_id: str, project_root: Path | None = None) -> dict[str, Any]:
    """Read frozen Phase 4 evaluation metrics and Phase 5 calibration/reliability metrics for UI display."""
    root = project_root or PROJECT_ROOT
    meta_p = root / "saved_models" / task_id / "selected_model" / "model_metadata.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"Missing Phase 4 model metadata for '{task_id}'.")

    meta = json.loads(meta_p.read_text(encoding="utf-8"))

    # Candidate model comparison from experiments.json
    exp_p = root / "reports" / "phase4" / "experiments.json"
    comparisons: list[dict[str, Any]] = []
    if exp_p.is_file():
        all_exps = json.loads(exp_p.read_text(encoding="utf-8"))
        for row in all_exps:
            if row.get("task_id") == task_id:
                comparisons.append(
                    {
                        "experiment_id": row.get("experiment_id"),
                        "model_name": row.get("model_name"),
                        "selection_status": row.get("selection_status"),
                        "cv_roc_auc_mean": row.get("cv_roc_auc_mean"),
                        "validation_metrics": row.get("validation_metrics"),
                        "test_metrics": row.get("test_metrics"),
                        "train_duration_sec": row.get("train_duration_sec"),
                    }
                )

    rel_p = root / "reports" / "phase5" / f"{task_id}_reliability.json"
    rel_data: dict[str, Any] = json.loads(rel_p.read_text(encoding="utf-8")) if rel_p.is_file() else {}

    return {
        "task_id": task_id,
        "model_name": meta.get("model_name"),
        "model_version": meta.get("model_version"),
        "mode": meta.get("mode"),
        "split_counts": meta.get("split_counts"),
        "selected_threshold": meta.get("selected_threshold"),
        "threshold_selection": meta.get("threshold_selection"),
        "cv_roc_auc_mean": meta.get("cv_roc_auc_mean"),
        "validation_metrics": meta.get("validation_metrics"),
        "test_metrics_at_selected_threshold": meta.get("test_metrics_at_selected_threshold"),
        "test_metrics_at_default_threshold": meta.get("test_metrics_at_default_threshold"),
        "test_bootstrap_ci": meta.get("test_bootstrap_ci"),
        "external_validation": meta.get("external_validation"),
        "model_comparisons": comparisons,
        "reliability_summary": {
            "calibration": rel_data.get("calibration"),
            "ood_detection": rel_data.get("ood_detection"),
            "conformal_prediction": rel_data.get("conformal_prediction"),
            "policy_ablation_test": rel_data.get("policy_ablation_test"),
            "robustness_test": rel_data.get("robustness_stress_tests") or rel_data.get("robustness_test"),
        }
        if rel_data
        else None,
        "research_use_only": True,
    }


def load_model_global_explanation(
    task_id: str,
    saved_models_dir: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Read saved Phase 6 global SHAP importance & faithfulness report for UI visualization."""
    root = project_root or PROJECT_ROOT
    sm_dir = saved_models_dir or (root / "saved_models")
    glob_p = sm_dir / task_id / "explainability" / "global_explanation.json"
    if not glob_p.is_file():
        raise FileNotFoundError(f"Global explanation artifact not found for '{task_id}'.")

    glob = json.loads(glob_p.read_text(encoding="utf-8"))
    xai_rep_p = root / "reports" / "phase6" / f"{task_id}_xai.json"
    xai_rep = json.loads(xai_rep_p.read_text(encoding="utf-8")) if xai_rep_p.is_file() else {}
    return {
        "task_id": task_id,
        "model_name": xai_rep.get("model_name"),
        "model_version": xai_rep.get("model_version"),
        "global_explanation": glob,
        "quality_and_faithfulness": xai_rep.get("quality_and_faithfulness"),
        "research_use_only": True,
    }
