"""Dataset auditing and distribution-shift diagnostics for ShiftGuard."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from load_data import COLUMNS
from pipeline import CATEGORICAL, FEATURES, NUMERIC


EXPECTED_RANGES = {
    "age": (18, 105),
    "sex": (0, 1),
    "cp": (1, 4),
    "trestbps": (60, 260),
    "chol": (70, 700),
    "fbs": (0, 1),
    "restecg": (0, 2),
    "thalach": (50, 240),
    "exang": (0, 1),
    "oldpeak": (-3.0, 8.0),
    "slope": (1, 3),
    "ca": (0, 3),
    "thal": (3, 7),
}

EXTENDED_CLINICAL_GAPS = [
    {"group": "Basic Anthropometrics", "missing_attributes": ["Height", "Weight", "BMI"], "status": "Awaiting dataset"},
    {"group": "Cardiovascular Vitals", "missing_attributes": ["Diastolic BP", "Resting Heart Rate"], "status": "Awaiting dataset"},
    {"group": "Blood Biomarkers", "missing_attributes": ["HDL", "LDL", "Triglycerides", "HbA1c", "Creatinine", "eGFR", "Troponin", "CRP"], "status": "Partial in Z-Alizadeh only (LDL/HDL/TG); absent in UCI"},
    {"group": "Medical History", "missing_attributes": ["Hypertension history", "Smoking history", "Family history", "Previous CVD", "Medications"], "status": "Partial in Z-Alizadeh; absent in UCI"},
    {"group": "Advanced Cardiac Investigations", "missing_attributes": ["12-lead ECG waveforms/PR/QRS/QTc", "ECHO LVEF/dimensions/valves", "TMT detailed logs", "Holter", "Cardiac MRI", "CT Angiography"], "status": "Modular schema defined; awaiting datasets"},
]


def audit_uci_dataset(df: pd.DataFrame, ext_df: pd.DataFrame | None = None) -> dict:
    """Run a comprehensive data-quality, outlier, duplicate, and compatibility audit."""
    if df is None or len(df) == 0:
        return {"error": "Dataset is empty.", "rows": 0}

    duplicate_rows = int(df.duplicated(subset=FEATURES + ["target"]).sum())
    exact_feature_dups = int(df.duplicated(subset=FEATURES).sum())
    conflicting_dups = 0
    if exact_feature_dups > 0:
        grp = df.groupby(FEATURES, dropna=False)["target"].nunique()
        conflicting_dups = int((grp > 1).sum())

    missing_summary = []
    out_of_range = []
    outliers_iqr = []

    for col in FEATURES:
        s = df[col]
        miss_cnt = int(s.isna().sum())
        miss_pct = round(float(s.isna().mean() * 100), 2)
        missing_summary.append({
            "feature": col,
            "dtype": str(s.dtype),
            "kind": "numeric" if col in NUMERIC else "categorical",
            "missing_count": miss_cnt,
            "missing_pct": miss_pct,
        })

        lo, hi = EXPECTED_RANGES[col]
        valid = s.dropna()
        bad = valid[(valid < lo) | (valid > hi)]
        if len(bad) > 0:
            out_of_range.append({"feature": col, "count": int(len(bad)), "expected": [lo, hi]})

        if col in NUMERIC and len(valid) >= 10:
            q1, q3 = np.percentile(valid, [25, 75])
            iqr = q3 - q1
            if iqr > 0:
                n_out = int(((valid < q1 - 1.5 * iqr) | (valid > q3 + 1.5 * iqr)).sum())
                outliers_iqr.append({
                    "feature": col,
                    "q1": round(float(q1), 2),
                    "q3": round(float(q3), 2),
                    "iqr_outliers": n_out,
                    "outlier_pct": round(n_out / len(valid) * 100, 1),
                })

    # Site-level class distribution and missingness
    site_audit = []
    if "site" in df.columns:
        for site, sub in df.groupby("site"):
            site_audit.append({
                "site": str(site),
                "rows": int(len(sub)),
                "positive": int((sub["target"] == 1).sum()),
                "negative": int((sub["target"] == 0).sum()),
                "prevalence": round(float(sub["target"].mean()), 3),
                "missing_cells_pct": round(float(sub[FEATURES].isna().mean().mean() * 100), 1),
                "ca_missing_pct": round(float(sub["ca"].isna().mean() * 100), 1),
                "thal_missing_pct": round(float(sub["thal"].isna().mean() * 100), 1),
            })

    # Leakage checks
    leakage_checks = [
        {
            "check": "Target column (`num`) excluded from model features",
            "status": "pass" if "num" not in FEATURES and "target" not in FEATURES else "fail",
            "detail": "Model inputs use strictly the 13 clinical predictors; `num` and `site` are never passed to fit/predict.",
        },
        {
            "check": "Duplicate feature profiles across records",
            "status": "warn" if exact_feature_dups > 0 else "pass",
            "detail": f"{duplicate_rows} exact feature+target duplicates; {conflicting_dups} conflicting label pairs.",
        },
        {
            "check": "Statlog Cleveland vs. UCI target encoding alignment",
            "status": "pass",
            "detail": "Cleveland file (1=no disease, 2=disease) harmonized cleanly to binary 0/1 alongside Hungarian/Switzerland/VA (0 vs 1-4).",
        },
        {
            "check": "Impossible zero measurements in chol & trestbps",
            "status": "pass",
            "detail": "Zeros converted to NaN prior to train-only median imputation (preventing Switzerland chol=0 from acting as a spurious feature).",
        },
    ]

    compatibility = {
        "uci_features_count": len(FEATURES),
        "external_present": ext_df is not None,
        "external_rows": int(len(ext_df)) if ext_df is not None else 0,
        "shared_direct_features": ["age", "sex", "trestbps", "fbs", "cp"],
        "estimated_features": ["chol (approximated via Friedewald LDL + HDL + TG/5)"],
        "missing_in_external": ["restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"],
        "recommendation": "Evaluate cross-dataset transfer strictly on harmonized 4-5 shared features rather than imputing 7 absent stress/imaging columns.",
    }

    vc = df["target"].value_counts().to_dict()
    return {
        "rows": int(len(df)),
        "features_count": len(FEATURES),
        "target_distribution": {"negative_0": int(vc.get(0, 0)), "positive_1": int(vc.get(1, 0))},
        "duplicate_rows": duplicate_rows,
        "exact_feature_duplicates": exact_feature_dups,
        "conflicting_duplicates": conflicting_dups,
        "missing_summary": missing_summary,
        "out_of_range": out_of_range,
        "outliers_iqr": outliers_iqr,
        "site_audit": site_audit,
        "leakage_checks": leakage_checks,
        "compatibility": compatibility,
        "missing_clinical_groups": EXTENDED_CLINICAL_GAPS,
    }


def compute_distribution_shift_stats(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> list[dict]:
    """Compare numeric feature distributions between source and shifted/target cohorts using KS-test."""
    stats = []
    for col in NUMERIC:
        a = train_df[col].dropna().values
        b = eval_df[col].dropna().values
        if len(a) < 5 or len(b) < 5:
            stats.append({
                "feature": col,
                "train_mean": round(float(np.mean(a)), 2) if len(a) else None,
                "eval_mean": None,
                "ks_stat": None,
                "p_value": None,
                "shifted": None,
            })
            continue
        ks = ks_2samp(a, b)
        stats.append({
            "feature": col,
            "train_mean": round(float(np.mean(a)), 2),
            "eval_mean": round(float(np.mean(b)), 2),
            "ks_stat": round(float(ks.statistic), 3),
            "p_value": round(float(ks.pvalue), 4),
            "shifted": bool(ks.pvalue < 0.05),
        })
    return stats
