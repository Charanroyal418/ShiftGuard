"""Phase 2 improved leakage-free data cleaning, feature engineering, compatibility, and validation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_processing.ecg_preprocessing import _flag_unphysiological_ecg_intervals
from data_processing.echo_preprocessing import UCI_ECHO_LEAKY_OR_ID_COLS
from data_processing.feature_engineering import PTBXLFeatureEngineer, UCITabularFeatureEngineer, ZAlizadehFeatureEngineer
from data_processing.phase2_catalog import (
    DATA_DOCS_DIR,
    DATA_EXTERNAL_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    PROJECT_ROOT,
)
from data_processing.pipeline_utils import build_feature_signature, cast_categoricals_to_str
from data_processing.splits import verify_no_group_overlap


class TrainOnlyPercentileClipper(BaseEstimator, TransformerMixin):
    """Clip extreme numeric tails using quantiles learned strictly from X_train."""

    def __init__(self, lower_q: float = 0.005, upper_q: float = 0.995) -> None:
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X: Any, y: Any = None) -> "TrainOnlyPercentileClipper":
        arr = np.asarray(X, dtype=np.float64)
        self.lower_bounds_ = np.nanquantile(arr, self.lower_q, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_q, axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64).copy()
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)


def build_phase2_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    feature_engineer: BaseEstimator | None = None,
    use_winsorization: bool = True,
    add_missing_indicators: bool = True,
) -> Pipeline:
    """Build Phase 2 pipeline keeping missingness flags unscaled 0/1 and tails winsorized on train only."""
    num_base_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if use_winsorization:
        num_base_steps.append(("clipper", TrainOnlyPercentileClipper(0.005, 0.995)))
    num_base_steps.append(("scaler", StandardScaler()))
    scaled_num_pipe = Pipeline(num_base_steps)

    if add_missing_indicators:
        num_transformer: Any = FeatureUnion(
            transformer_list=[
                ("scaled", scaled_num_pipe),
                ("missing_flag", MissingIndicator(features="missing-only", error_on_new=False)),
            ]
        )
    else:
        num_transformer = scaled_num_pipe

    cat_pipe = Pipeline(
        [
            ("cast_str", FunctionTransformer(cast_categoricals_to_str, validate=False)),
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", num_transformer, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", cat_pipe, categorical_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    steps: list[tuple[str, Any]] = []
    if feature_engineer is not None:
        steps.append(("feature_engineer", feature_engineer))
    steps.append(("column_transformer", ct))
    return Pipeline(steps)


def split_stratified_grouped_v2(
    df: pd.DataFrame,
    target_col: str,
    group_col: str | None = None,
    stratify_col: str | None = None,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 split preserving zero group overlap in both train/test and val/test."""
    work = df.reset_index(drop=True).copy()
    strat_series = work[stratify_col] if stratify_col and stratify_col in work.columns else work[target_col]
    if strat_series.value_counts().min() < 2:
        strat_series = work[target_col]

    groups = work[group_col] if group_col and group_col in work.columns else None
    use_groups = groups is not None and groups.nunique() < len(work)

    if use_groups and groups is not None:
        sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_seed)
        tv_idx, test_idx = next(sgkf_outer.split(work, strat_series, groups))
        tv_df = work.iloc[tv_idx].reset_index(drop=True)
        test_df = work.iloc[test_idx].reset_index(drop=True)

        tv_strat = tv_df[stratify_col] if stratify_col and stratify_col in tv_df.columns else tv_df[target_col]
        if tv_strat.value_counts().min() < 2:
            tv_strat = tv_df[target_col]
        sgkf_inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_seed)
        tr_idx, val_idx = next(sgkf_inner.split(tv_df, tv_strat, tv_df[group_col]))
        return (
            tv_df.iloc[tr_idx].reset_index(drop=True),
            tv_df.iloc[val_idx].reset_index(drop=True),
            test_df,
        )

    skf_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)
    tv_idx, test_idx = next(skf_outer.split(work, strat_series))
    tv_df = work.iloc[tv_idx].reset_index(drop=True)
    test_df = work.iloc[test_idx].reset_index(drop=True)

    tv_strat = tv_df[stratify_col] if stratify_col and stratify_col in tv_df.columns else tv_df[target_col]
    if tv_strat.value_counts().min() < 2:
        tv_strat = tv_df[target_col]
    skf_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)
    tr_idx, val_idx = next(skf_inner.split(tv_df, tv_strat))
    return (
        tv_df.iloc[tr_idx].reset_index(drop=True),
        tv_df.iloc[val_idx].reset_index(drop=True),
        test_df,
    )


class UCIPhase2FeatureEngineer(UCITabularFeatureEngineer):
    """Extends Phase 3 UCI engineer with intake-available hemodynamic & chronotropic deficit features."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = super().transform(X)
        age = pd.to_numeric(out["age"], errors="coerce") if "age" in out.columns else pd.Series(np.nan, index=out.index)
        thalach = pd.to_numeric(out["thalach"], errors="coerce") if "thalach" in out.columns else pd.Series(np.nan, index=out.index)
        trestbps = pd.to_numeric(out["trestbps"], errors="coerce") if "trestbps" in out.columns else pd.Series(np.nan, index=out.index)
        oldpeak = pd.to_numeric(out["oldpeak"], errors="coerce") if "oldpeak" in out.columns else pd.Series(np.nan, index=out.index)
        exang = pd.to_numeric(out["exang"], errors="coerce") if "exang" in out.columns else pd.Series(0.0, index=out.index)

        pred_max = 220.0 - age
        out["chronotropic_reserve_deficit"] = np.where(pred_max.notna() & thalach.notna(), np.maximum(0.0, pred_max - thalach), np.nan)
        out["age_trestbps_load"] = np.where(age.notna() & trestbps.notna(), (age * trestbps) / 100.0, np.nan)
        out["ischemic_burden_proxy"] = np.where(oldpeak.notna(), oldpeak * (1.0 + exang.fillna(0.0)), np.nan)
        out["hypertensive_bp_flag"] = np.where(trestbps.notna(), (trestbps >= 140.0).astype(float), np.nan)
        return out


class ZAlizadehPhase2FeatureEngineer(ZAlizadehFeatureEngineer):
    """Extends Phase 3 Z-Alizadeh engineer with intake-available anthropometric, BP & ECG counts."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = super().transform(X)
        bp = pd.to_numeric(out["BP"], errors="coerce") if "BP" in out.columns else pd.Series(np.nan, index=out.index)
        pr = pd.to_numeric(out["PR"], errors="coerce") if "PR" in out.columns else pd.Series(np.nan, index=out.index)
        wt = pd.to_numeric(out["Weight"], errors="coerce") if "Weight" in out.columns else pd.Series(np.nan, index=out.index)
        ht = pd.to_numeric(out["Length"], errors="coerce") if "Length" in out.columns else pd.Series(np.nan, index=out.index)

        out["rate_pressure_product"] = np.where(bp.notna() & pr.notna(), bp * pr, np.nan)
        out["bmi_derived_check"] = np.where(wt.notna() & ht.notna() & (ht > 0), wt / ((ht / 100.0) ** 2), np.nan)
        out["hypertensive_bp_flag"] = np.where(bp.notna(), (bp >= 140.0).astype(float), np.nan)

        ecg_flags = []
        for col in ("Q Wave", "St Elevation", "St Depression", "Tinversion"):
            if col in out.columns:
                ecg_flags.append(pd.to_numeric(out[col], errors="coerce").fillna(0.0))
        out["ischemic_ecg_sign_count"] = np.sum(ecg_flags, axis=0) if ecg_flags else 0.0
        return out


class PTBXLPhase2FeatureEngineer(PTBXLFeatureEngineer):
    """Extends Phase 3 PTB-XL engineer with ST dispersion and abnormal lead counts."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = super().transform(X)
        st_cols = [f"ST_Amp80ms_{lead}" for lead in ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6") if f"ST_Amp80ms_{lead}" in out.columns]
        if st_cols:
            mat = out[st_cols].apply(pd.to_numeric, errors="coerce")
            out["st80_dispersion_mv"] = mat.std(axis=1, skipna=True)
            out["st80_elevated_lead_count"] = (mat > 0.10).sum(axis=1)
            out["st80_depressed_lead_count"] = (mat < -0.05).sum(axis=1)
        if "PR_Int_Global" in out.columns and "QRS_Dur_Global" in out.columns:
            pr = pd.to_numeric(out["PR_Int_Global"], errors="coerce")
            qrs = pd.to_numeric(out["QRS_Dur_Global"], errors="coerce")
            out["pr_to_qrs_ratio"] = np.where(pr.notna() & qrs.notna() & (qrs > 0), pr / qrs, np.nan)
        return out


class EchoPhase2FeatureEngineer(BaseEstimator, TransformerMixin):
    """Intake-safe baseline echocardiographic ratios (zero survival-time leakage)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "EchoPhase2FeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        fs = pd.to_numeric(out["fractional_shortening"], errors="coerce") if "fractional_shortening" in out.columns else pd.Series(np.nan, index=out.index)
        wmi = pd.to_numeric(out["wall_motion_index"], errors="coerce") if "wall_motion_index" in out.columns else pd.Series(np.nan, index=out.index)
        lvdd = pd.to_numeric(out["lvdd"], errors="coerce") if "lvdd" in out.columns else pd.Series(np.nan, index=out.index)
        age = pd.to_numeric(out["age_at_heart_attack"], errors="coerce") if "age_at_heart_attack" in out.columns else pd.Series(np.nan, index=out.index)

        out["contractile_reserve_ratio"] = np.where(fs.notna() & wmi.notna() & (wmi > 0), fs / wmi, np.nan)
        out["ventricular_dilation_severity"] = np.where(lvdd.notna() & wmi.notna(), lvdd * wmi, np.nan)
        out["elderly_mi_risk_interaction"] = np.where(age.notna() & wmi.notna(), age * wmi, np.nan)
        return out


def _save_v2_bundle(
    out_dir: Path,
    bundle_name: str,
    tr_df: pd.DataFrame,
    val_df: pd.DataFrame,
    te_df: pd.DataFrame,
    raw_cols: list[str],
    target_col: str,
    pipeline: Pipeline,
    id_col: str,
    quality_deltas: dict[str, Any],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    X_tr = pipeline.fit_transform(tr_df[raw_cols])
    X_val = pipeline.transform(val_df[raw_cols])
    X_te = pipeline.transform(te_df[raw_cols])

    y_tr = tr_df[target_col].astype(int).to_numpy()
    y_val = val_df[target_col].astype(int).to_numpy()
    y_te = te_df[target_col].astype(int).to_numpy()

    np.save(out_dir / "X_train.npy", X_tr.astype(np.float32))
    np.save(out_dir / "X_val.npy", X_val.astype(np.float32))
    np.save(out_dir / "X_test.npy", X_te.astype(np.float32))
    np.save(out_dir / "y_train.npy", y_tr)
    np.save(out_dir / "y_val.npy", y_val)
    np.save(out_dir / "y_test.npy", y_te)
    joblib.dump(pipeline, out_dir / "preprocessor.joblib")

    verify_no_group_overlap(tr_df[id_col], val_df[id_col])
    verify_no_group_overlap(tr_df[id_col], te_df[id_col])
    verify_no_group_overlap(val_df[id_col], te_df[id_col])

    sig_tr = set(build_feature_signature(tr_df, raw_cols))
    sig_val = set(build_feature_signature(val_df, raw_cols))
    sig_te = set(build_feature_signature(te_df, raw_cols))

    meta = {
        "bundle_name": bundle_name,
        "counts": {"train": int(len(tr_df)), "val": int(len(val_df)), "test": int(len(te_df)), "total": int(len(tr_df) + len(val_df) + len(te_df))},
        "class_balance": {
            "train": {str(k): int(v) for k, v in pd.Series(y_tr).value_counts().items()},
            "val": {str(k): int(v) for k, v in pd.Series(y_val).value_counts().items()},
            "test": {str(k): int(v) for k, v in pd.Series(y_te).value_counts().items()},
        },
        "transformed_feature_count": int(X_tr.shape[1]),
        "leakage_checks": {
            f"{id_col}_overlap": 0,
            "train_val_exact_overlap": len(sig_tr & sig_val),
            "train_test_exact_overlap": len(sig_tr & sig_te),
            "val_test_exact_overlap": len(sig_val & sig_te),
            "preprocessor_fitted_on": "train_only",
        },
        "quality_improvements": quality_deltas,
        **(extra_meta or {}),
    }
    (out_dir / "split_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def process_uci_v2(cleaned_csv: Path, out_root: Path) -> dict[str, Any]:
    """Generate clean Phase 2 v2 bundles for Cleveland, Multisite (deduplicated & negative oldpeak fixed), and Harmonized."""
    df = pd.read_csv(cleaned_csv)
    raw_predictors = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
    num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "pct_predicted_max_hr", "st_depression_hr_ratio", "rate_pressure_proxy", "chronotropic_reserve_deficit", "age_trestbps_load", "ischemic_burden_proxy"]
    cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal", "chol_was_zero_flag", "trestbps_was_zero_flag", "oldpeak_was_negative_flag", "hypertensive_bp_flag"]

    df = df[df["target_cad"].notna()].copy()
    # Fix #1: clean 12 unphysiological negative oldpeak values -> NaN + explicit flag
    oldpeak_num = pd.to_numeric(df["oldpeak"], errors="coerce")
    neg_mask = oldpeak_num.notna() & (oldpeak_num < 0.0)
    df["oldpeak_was_negative_flag"] = neg_mask
    df.loc[neg_mask, "oldpeak"] = np.nan

    # Add signature before deduplication
    df["_sig"] = build_feature_signature(df, raw_predictors)
    n_before = len(df)
    # Remove exact predictor duplicates for clean Multisite modeling
    dedup_df = df.drop_duplicates(subset=["_sig"], keep="first").reset_index(drop=True)
    dups_removed = int(n_before - len(dedup_df))

    results: dict[str, Any] = {}

    # 1. Cleveland v2
    clev = dedup_df[dedup_df["site"] == "cleveland"].reset_index(drop=True)
    tr_c, val_c, te_c = split_stratified_grouped_v2(clev, target_col="target_cad", group_col="_sig")
    pipe_c = build_phase2_preprocessor(num_cols, cat_cols, feature_engineer=UCIPhase2FeatureEngineer(), add_missing_indicators=True)
    results["uci_heart_cleveland_v2"] = _save_v2_bundle(
        out_root / "uci_heart_cleveland_v2",
        "uci_heart_cleveland_v2",
        tr_c,
        val_c,
        te_c,
        [*raw_predictors, "chol_was_zero_flag", "trestbps_was_zero_flag", "oldpeak_was_negative_flag"],
        "target_cad",
        pipe_c,
        "patient_uid",
        {"negative_oldpeak_cleaned": int(clev["oldpeak_was_negative_flag"].sum()), "duplicates_removed": 0},
    )

    # 2. Multisite v2 (clean deduplicated + hospital-missing-indicator-free option)
    dedup_df["_site_target"] = dedup_df["site"].astype(str) + "_" + dedup_df["target_cad"].astype(int).astype(str)
    tr_m, val_m, te_m = split_stratified_grouped_v2(dedup_df, target_col="target_cad", group_col="_sig", stratify_col="_site_target")
    pipe_m_noleak = build_phase2_preprocessor(num_cols, ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal", "hypertensive_bp_flag"], feature_engineer=UCIPhase2FeatureEngineer(), add_missing_indicators=False)
    results["uci_heart_multisite_v2"] = _save_v2_bundle(
        out_root / "uci_heart_multisite_v2",
        "uci_heart_multisite_v2",
        tr_m,
        val_m,
        te_m,
        raw_predictors,
        "target_cad",
        pipe_m_noleak,
        "patient_uid",
        {
            "negative_oldpeak_cleaned": int(neg_mask.sum()),
            "duplicates_removed": dups_removed,
            "site_missing_indicators_dropped": True,
        },
    )

    # 3. Harmonized v2 (expanded shared schema WITHOUT mismatched exang: age, sex, trestbps, fbs_gt_120, typical_chest_pain, resting_ecg_abnormal)
    harm = pd.DataFrame(
        {
            "patient_uid": dedup_df["patient_uid"],
            "site": dedup_df["site"],
            "age": pd.to_numeric(dedup_df["age"], errors="coerce"),
            "sex": dedup_df["sex"],
            "trestbps": pd.to_numeric(dedup_df["trestbps"], errors="coerce"),
            "fbs_gt_120": dedup_df["fbs"],
            "typical_chest_pain": np.where(dedup_df["cp"].notna(), (dedup_df["cp"] == 1).astype(float), np.nan),
            "resting_ecg_abnormal": np.where(dedup_df["restecg"].notna(), (dedup_df["restecg"] > 0).astype(float), np.nan),
            "target_cad": dedup_df["target_cad"],
        }
    )
    harm["_sig"] = build_feature_signature(harm, ["age", "sex", "trestbps", "fbs_gt_120", "typical_chest_pain", "resting_ecg_abnormal"])
    harm["_site_target"] = harm["site"].astype(str) + "_" + harm["target_cad"].astype(int).astype(str)
    tr_h, val_h, te_h = split_stratified_grouped_v2(harm, target_col="target_cad", group_col="_sig", stratify_col="_site_target")
    pipe_h = build_phase2_preprocessor(["age", "trestbps"], ["sex", "fbs_gt_120", "typical_chest_pain", "resting_ecg_abnormal"], add_missing_indicators=False)
    results["uci_harmonized_cross_cohort_v2"] = _save_v2_bundle(
        out_root / "uci_harmonized_cross_cohort_v2",
        "uci_harmonized_cross_cohort_v2",
        tr_h,
        val_h,
        te_h,
        ["age", "sex", "trestbps", "fbs_gt_120", "typical_chest_pain", "resting_ecg_abnormal"],
        "target_cad",
        pipe_h,
        "patient_uid",
        {"excluded_mismatched_exang": True, "shared_non_invasive_features": 6},
    )
    return results


def process_z_alizadeh_v2(cleaned_csv: Path, out_root: Path) -> dict[str, Any]:
    """Generate clean Phase 2 v2 bundle for Z-Alizadeh Sani with proper binary vs continuous typing."""
    df = pd.read_csv(cleaned_csv)
    df = df[df["target_cad"].notna()].copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip().str.lower().replace({"fmale": "female"})

    raw_cols = [c for c in df.columns if c not in {"cohort", "patient_uid", "Cath", "target_cad"}]
    eng_sample = ZAlizadehPhase2FeatureEngineer().transform(df[raw_cols])
    all_cols = list(eng_sample.columns)

    # Separate true binary 0/1 flags + object categoricals from continuous lab/vital measurements
    cat_cols = [
        c
        for c in all_cols
        if not pd.api.types.is_numeric_dtype(eng_sample[c])
        or eng_sample[c].dropna().nunique() <= 2
        or c in {"Function Class", "Region RWMA"}
    ]
    num_cols = [c for c in all_cols if c not in cat_cols]

    df["_sig"] = build_feature_signature(df, raw_cols)
    tr, val, te = split_stratified_grouped_v2(df, target_col="target_cad", group_col="_sig")
    pipe = build_phase2_preprocessor(num_cols, cat_cols, feature_engineer=ZAlizadehPhase2FeatureEngineer(), add_missing_indicators=False)
    return _save_v2_bundle(
        out_root / "z_alizadeh_sani_v2",
        "z_alizadeh_sani_v2",
        tr,
        val,
        te,
        raw_cols,
        "target_cad",
        pipe,
        "patient_uid",
        {"binary_indicators_separated_from_scaler": len(cat_cols), "continuous_features_scaled": len(num_cols)},
    )


def process_echo_v2(cleaned_csv: Path, out_root: Path) -> dict[str, Any]:
    """Generate clean Phase 2 v2 bundle for UCI Echocardiogram with baseline intake-safe ratios."""
    df = pd.read_csv(cleaned_csv)
    df = df[df["alive_at_1"].notna()].copy()
    raw_cols = [c for c in df.columns if c not in UCI_ECHO_LEAKY_OR_ID_COLS]
    num_cols = [c for c in raw_cols if c != "pericardial_effusion"] + [
        "contractile_reserve_ratio",
        "ventricular_dilation_severity",
        "elderly_mi_risk_interaction",
    ]
    cat_cols = ["pericardial_effusion"]
    tr, val, te = split_stratified_grouped_v2(df, target_col="alive_at_1")
    pipe = build_phase2_preprocessor(num_cols, cat_cols, feature_engineer=EchoPhase2FeatureEngineer(), add_missing_indicators=True)
    return _save_v2_bundle(
        out_root / "uci_echocardiogram_v2",
        "uci_echocardiogram_v2",
        tr,
        val,
        te,
        raw_cols,
        "alive_at_1",
        pipe,
        "echo_record_id",
        {"leaky_followup_cols_excluded": len(UCI_ECHO_LEAKY_OR_ID_COLS)},
    )


def audit_statlog_cleveland_overlap(
    cleveland_cleaned_csv: Path,
    statlog_raw_dir: Path,
) -> dict[str, Any]:
    """Verify exact 270-row patient overlap between UCI Statlog Heart (ID 145) and UCI Cleveland (ID 45)."""
    dat_files = sorted(statlog_raw_dir.rglob("heart.dat")) if statlog_raw_dir.exists() else []
    if not dat_files or not cleveland_cleaned_csv.is_file():
        return {"status": "not_run_missing_files", "overlap_rows": None}

    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "statlog_target"]
    st = pd.read_csv(dat_files[0], sep=r"\s+", header=None, names=cols)
    cl = pd.read_csv(cleveland_cleaned_csv)
    cl = cl[cl["site"] == "cleveland"].copy()

    sig_cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
    for c in sig_cols:
        st[c] = pd.to_numeric(st[c], errors="coerce").astype(float)
        cl[c] = pd.to_numeric(cl[c], errors="coerce").astype(float)
    st_sigs = set(build_feature_signature(st, sig_cols))
    cl_sigs = set(build_feature_signature(cl, sig_cols))
    overlap = len(st_sigs & cl_sigs)

    return {
        "status": "audited",
        "statlog_rows": int(len(st)),
        "cleveland_rows": int(len(cl)),
        "exact_13_feature_overlap_rows": int(overlap),
        "overlap_percentage_of_statlog": round(float(overlap / len(st) * 100.0), 2) if len(st) else 0.0,
        "merge_decision": "REJECT_POOLING_DUPLICATE_COHORT" if overlap > 0 else "NO_EXACT_OVERLAP",
    }


def process_heart_failure_external(hf_raw_dir: Path, out_external_dir: Path) -> dict[str, Any]:
    """Clean UCI Heart Failure Clinical Records (ID 519) as separate external mortality cohort."""
    csv_files = sorted(hf_raw_dir.rglob("*.csv")) if hf_raw_dir.exists() else []
    if not csv_files:
        return {"status": "not_downloaded", "rows": 0}

    df = pd.read_csv(csv_files[0])
    out_external_dir.mkdir(parents=True, exist_ok=True)
    df.insert(0, "patient_uid", [f"uci_hf_{i:04d}" for i in range(1, len(df) + 1)])
    df.to_csv(out_external_dir / "heart_failure_clinical_records_cleaned.csv", index=False)
    return {
        "status": "cleaned_external_benchmark",
        "rows": int(len(df)),
        "duplicates": int(df.duplicated().sum()),
        "missing_total": int(df.isna().sum().sum()),
        "death_event_positive": int((df["DEATH_EVENT"] == 1).sum()) if "DEATH_EVENT" in df.columns else None,
        "poolable_with_uci_echo": False,
        "compatibility_note": "Heart failure cohort with serum creatinine/sodium/EF% and follow-up 'time' column; incompatible for pooling with post-MI M-mode UCI Echocardiogram.",
    }


def run_phase2_pipeline(root_dir: Path | None = None) -> dict[str, Any]:
    """Run Phase 2 cleaning, feature engineering, compatibility checks, and automated validation."""
    root = root_dir or PROJECT_ROOT
    data_v2_dir = root / "data" / "processed" / "v2"
    raw_cleaned = root / "datasets" / "processed"

    outputs: dict[str, Any] = {}
    if (raw_cleaned / "uci_heart_disease_cleaned.csv").is_file():
        outputs.update(process_uci_v2(raw_cleaned / "uci_heart_disease_cleaned.csv", data_v2_dir))
    if (raw_cleaned / "external_z_alizadeh_sani_cleaned.csv").is_file():
        outputs["z_alizadeh_sani_v2"] = process_z_alizadeh_v2(raw_cleaned / "external_z_alizadeh_sani_cleaned.csv", data_v2_dir)
    if (raw_cleaned / "uci_echocardiogram_cleaned.csv").is_file():
        outputs["uci_echocardiogram_v2"] = process_echo_v2(raw_cleaned / "uci_echocardiogram_cleaned.csv", data_v2_dir)

    # PTB-XL Phase 2 collinearity & interval check audit (preserving 21,795-row patient-disjoint fold layout)
    ptbxl_dir = root / "datasets" / "processed" / "model_ready" / "ptbxl_ecg_structured"
    if (ptbxl_dir / "X_train.npy").is_file():
        X_tr_ptb = np.load(ptbxl_dir / "X_train.npy", mmap_mode="r")
        corr = np.corrcoef(X_tr_ptb[:5000], rowvar=False)
        upper = np.abs(np.triu(corr, k=1))
        high_corr = int(np.nansum(upper >= 0.94))
        outputs["ptbxl_ecg_v2_audit"] = {
            "status": "audited_existing_279_features",
            "train_rows": int(X_tr_ptb.shape[0]),
            "feature_count": int(X_tr_ptb.shape[1]),
            "collinear_pairs_ge_0_94_sample5k": high_corr,
            "all_finite_train": bool(np.isfinite(X_tr_ptb).all()),
        }

    statlog_audit = audit_statlog_cleveland_overlap(
        raw_cleaned / "uci_heart_disease_cleaned.csv",
        root / "data" / "raw" / "uci_statlog_heart_145",
    )
    hf_audit = process_heart_failure_external(
        root / "data" / "raw" / "uci_heart_failure_519",
        root / "data" / "external",
    )

    validation_checks = {
        name: {
            "zero_leakage": (
                info["leakage_checks"]["train_val_exact_overlap"] == 0
                and info["leakage_checks"]["train_test_exact_overlap"] == 0
            )
            if "leakage_checks" in info
            else True,
            "info": info,
        }
        for name, info in outputs.items()
    }

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "v2_bundles": outputs,
        "statlog_overlap_audit": statlog_audit,
        "heart_failure_external": hf_audit,
        "validation_passed": all(v["zero_leakage"] for v in validation_checks.values()),
    }
    docs_dir = root / "data" / "documentation"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "phase2_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
