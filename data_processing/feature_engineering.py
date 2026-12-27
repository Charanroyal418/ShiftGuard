"""Documented, leakage-free clinical feature engineering transformers for ShiftGuard Phase 3."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


@dataclass(frozen=True)
class EngineeredFeatureDoc:
    dataset_group: str
    feature_name: str
    source_variables: tuple[str, ...]
    calculation: str
    unit: str
    missing_handling: str
    clinical_rationale: str
    limitations: str


ENGINEERED_FEATURE_DOCS: tuple[EngineeredFeatureDoc, ...] = (
    EngineeredFeatureDoc(
        dataset_group="uci_heart_disease",
        feature_name="pct_predicted_max_hr",
        source_variables=("thalach", "age"),
        calculation="thalach / (220.0 - age)",
        unit="ratio (fraction of predicted max HR)",
        missing_handling="Returns NaN when thalach or age is missing or (220 - age) <= 0.",
        clinical_rationale="Measures chronotropic reserve during stress testing; chronotropic incompetence is associated with myocardial ischemia.",
        limitations="Fox 220 - age formula is a population heuristic and beta-blocker use is unrecorded in UCI.",
    ),
    EngineeredFeatureDoc(
        dataset_group="uci_heart_disease",
        feature_name="st_depression_hr_ratio",
        source_variables=("oldpeak", "thalach"),
        calculation="oldpeak / thalach",
        unit="mm / bpm",
        missing_handling="Returns NaN when oldpeak or thalach is missing or thalach <= 0.",
        clinical_rationale="Rate-adjusted ST-segment depression proxy normalized by achieved peak heart rate.",
        limitations="True ST/HR index uses exercise-induced change in heart rate rather than peak heart rate alone.",
    ),
    EngineeredFeatureDoc(
        dataset_group="uci_heart_disease",
        feature_name="rate_pressure_proxy",
        source_variables=("thalach", "trestbps"),
        calculation="thalach * trestbps",
        unit="bpm * mmHg",
        missing_handling="Returns NaN when thalach or resting trestbps is missing.",
        clinical_rationale="Proxy myocardial oxygen demand product combining peak achieved heart rate and baseline systolic BP.",
        limitations="Uses resting systolic BP instead of peak exercise systolic BP, which is unavailable in UCI.",
    ),
    EngineeredFeatureDoc(
        dataset_group="z_alizadeh_sani",
        feature_name="atherogenic_ldl_hdl_ratio",
        source_variables=("LDL", "HDL"),
        calculation="LDL / HDL",
        unit="ratio (mg/dL / mg/dL)",
        missing_handling="Returns NaN when LDL or HDL is missing or HDL <= 0.",
        clinical_rationale="Established atherogenic lipid balance index complementary to total cholesterol.",
        limitations="Sensitive to very low HDL denominators and fasting state.",
    ),
    EngineeredFeatureDoc(
        dataset_group="z_alizadeh_sani",
        feature_name="tg_hdl_ratio",
        source_variables=("TG", "HDL"),
        calculation="TG / HDL",
        unit="ratio (mg/dL / mg/dL)",
        missing_handling="Returns NaN when TG or HDL is missing or HDL <= 0.",
        clinical_rationale="Proxy marker for insulin resistance and small dense LDL particle phenotype.",
        limitations="Non-fasting triglyceride elevation inflates the ratio.",
    ),
    EngineeredFeatureDoc(
        dataset_group="z_alizadeh_sani",
        feature_name="friedewald_non_hdl_chol",
        source_variables=("LDL", "TG"),
        calculation="LDL + (TG / 5.0)",
        unit="mg/dL (approx)",
        missing_handling="Returns NaN when LDL or TG is missing.",
        clinical_rationale="Approximates non-HDL atherogenic lipoprotein cholesterol when total cholesterol is unrecorded.",
        limitations="Friedewald VLDL approximation (TG/5) is inaccurate when TG > 400 mg/dL.",
    ),
    EngineeredFeatureDoc(
        dataset_group="z_alizadeh_sani",
        feature_name="neutrophil_lymphocyte_ratio",
        source_variables=("Neut", "Lymph"),
        calculation="Neut / Lymph",
        unit="ratio (% / %)",
        missing_handling="Returns NaN when Neut or Lymph is missing or Lymph <= 0.",
        clinical_rationale="Systemic inflammatory hematologic ratio studied in coronary atherosclerosis severity.",
        limitations="Non-specific; elevated by infection, stress, or corticosteroid therapy.",
    ),
    EngineeredFeatureDoc(
        dataset_group="z_alizadeh_sani",
        feature_name="resting_shock_index",
        source_variables=("PR", "BP"),
        calculation="PR / BP",
        unit="bpm / mmHg",
        missing_handling="Returns NaN when resting PR or BP is missing or BP <= 0.",
        clinical_rationale="Simple hemodynamic ratio screening tachycardia relative to systolic blood pressure.",
        limitations="Reflects resting snapshot only; influenced by white-coat stress or rate-control drugs.",
    ),
    EngineeredFeatureDoc(
        dataset_group="ptbxl_unig_ecg",
        feature_name="frontal_qrs_t_angle_deg",
        source_variables=("QRS_AxisFront_Global", "T_AxisFront_Global"),
        calculation="min(|QRS_axis - T_axis| mod 360, 360 - (|QRS_axis - T_axis| mod 360))",
        unit="degrees (0-180)",
        missing_handling="Returns NaN when either axis measurement is missing.",
        clinical_rationale="Frontal QRS-T discordance is a well-established marker of ventricular repolarization heterogeneity and ischemia.",
        limitations="Depends on automated Uni-G axis estimation; planar projection omits sagittal/transverse spatial component.",
    ),
    EngineeredFeatureDoc(
        dataset_group="ptbxl_unig_ecg",
        feature_name="st80_max_abs_mv",
        source_variables=("ST_Amp80ms_I..ST_Amp80ms_V6 (12 leads)",),
        calculation="max(|ST_Amp80ms_lead| across 12 leads)",
        unit="mV",
        missing_handling="Computed across available leads per ECG; NaN only if all 12 leads are missing.",
        clinical_rationale="Summarizes peak J+80ms ST-segment shift magnitude across all standard 12 leads.",
        limitations="Automated Uni-G fiducial amplitude without raw waveform visual over-read cannot distinguish early repolarization from injury.",
    ),
    EngineeredFeatureDoc(
        dataset_group="ptbxl_unig_ecg",
        feature_name="st80_max_elevation_mv",
        source_variables=("ST_Amp80ms_I..ST_Amp80ms_V6 (12 leads)",),
        calculation="max(ST_Amp80ms_lead across 12 leads)",
        unit="mV",
        missing_handling="Computed across available leads per ECG; NaN if all 12 leads are missing.",
        clinical_rationale="Captures peak positive ST shift across 12 leads.",
        limitations="Not adjusted for lead-specific benign ST thresholds or QRS morphology (e.g., LBBB/pacing).",
    ),
    EngineeredFeatureDoc(
        dataset_group="ptbxl_unig_ecg",
        feature_name="st80_min_depression_mv",
        source_variables=("ST_Amp80ms_I..ST_Amp80ms_V6 (12 leads)",),
        calculation="min(ST_Amp80ms_lead across 12 leads)",
        unit="mV",
        missing_handling="Computed across available leads per ECG; NaN if all 12 leads are missing.",
        clinical_rationale="Captures maximal J+80ms ST depression across 12 leads.",
        limitations="Reciprocal depression and strain patterns cannot be distinguished without clinical context.",
    ),
    EngineeredFeatureDoc(
        dataset_group="ptbxl_unig_ecg",
        feature_name="sokolow_lyon_lvh_mv",
        source_variables=("S_Amp_V1", "R_Amp_V5", "R_Amp_V6"),
        calculation="|S_Amp_V1| + max(|R_Amp_V5|, |R_Amp_V6|)",
        unit="mV",
        missing_handling="Returns NaN when S_Amp_V1 or both R_Amp_V5/V6 are missing.",
        clinical_rationale="Standard Sokolow-Lyon voltage criterion for left ventricular hypertrophy (HYP superclass).",
        limitations="Body habitus and lead placement affect surface voltage amplitudes.",
    ),
    EngineeredFeatureDoc(
        dataset_group="ptbxl_unig_ecg",
        feature_name="cornell_lvh_mv",
        source_variables=("R_Amp_aVL", "S_Amp_V3"),
        calculation="|R_Amp_aVL| + |S_Amp_V3|",
        unit="mV",
        missing_handling="Returns NaN when either R_Amp_aVL or S_Amp_V3 is missing.",
        clinical_rationale="Cornell voltage criterion complementary to Sokolow-Lyon for LVH detection.",
        limitations="Sex-specific diagnostic cutoffs differ clinically.",
    ),
    EngineeredFeatureDoc(
        dataset_group="ptbxl_unig_ecg",
        feature_name="precordial_r_progression_diff",
        source_variables=("R_Amp_V5", "R_Amp_V1"),
        calculation="R_Amp_V5 - R_Amp_V1",
        unit="mV",
        missing_handling="Returns NaN when R_Amp_V5 or R_Amp_V1 is missing.",
        clinical_rationale="Quantifies precordial R-wave progression; blunted/reversed progression occurs in anterior MI or bundle branch block.",
        limitations="Affected by precordial electrode placement shifts.",
    ),
    EngineeredFeatureDoc(
        dataset_group="ptbxl_unig_ecg",
        feature_name="t_inversion_lead_count",
        source_variables=("T_Amp_I..T_Amp_V6 (excluding aVR)",),
        calculation="count(T_Amp < -0.10 mV across non-aVR leads)",
        unit="count",
        missing_handling="Counts available leads meeting threshold; NaN if all non-aVR T amplitudes are missing.",
        clinical_rationale="Burden of pathological T-wave inversion indicating myocardial ischemia, strain, or conduction abnormality.",
        limitations="Juvenile T-wave inversion in V1-V3 can occur normally.",
    ),
    EngineeredFeatureDoc(
        dataset_group="ptbxl_unig_ecg",
        feature_name="pathological_q_min_mv",
        source_variables=("Q_Amp_I..Q_Amp_V6 (excluding aVR)",),
        calculation="min(Q_Amp across non-aVR leads)",
        unit="mV",
        missing_handling="NaN if all non-aVR Q amplitudes are missing.",
        clinical_rationale="Captures deepest Q-wave deflection associated with prior or acute myocardial infarction (MI superclass).",
        limitations="Does not include Q-wave duration >= 40 ms.",
    ),
    EngineeredFeatureDoc(
        dataset_group="ptbxl_unig_ecg",
        feature_name="qtc_method_spread_ms",
        source_variables=("QT_IntBazett_Global", "QT_IntFramingham_Global"),
        calculation="QT_IntBazett_Global - QT_IntFramingham_Global",
        unit="ms",
        missing_handling="Returns NaN if either QTc formula value is missing.",
        clinical_rationale="Highlights rate-dependent Bazett over-correction during tachycardia/bradycardia.",
        limitations="Automated fiducial QT offset dependency.",
    ),
)


def _safe_divide(numerator: pd.Series, denominator: pd.Series, require_positive_denom: bool = True) -> pd.Series:
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce")
    valid = num.notna() & den.notna() & ((den > 0) if require_positive_denom else (den != 0))
    out = pd.Series(np.nan, index=num.index, dtype="float64")
    out.loc[valid] = num.loc[valid] / den.loc[valid]
    return out


class UCITabularFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless row-wise clinical feature engineer for UCI Heart Disease."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "UCITabularFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        age = pd.to_numeric(df["age"], errors="coerce")
        thalach = pd.to_numeric(df["thalach"], errors="coerce")
        trestbps = pd.to_numeric(df["trestbps"], errors="coerce")
        oldpeak = pd.to_numeric(df["oldpeak"], errors="coerce")

        df["pct_predicted_max_hr"] = _safe_divide(thalach, 220.0 - age, require_positive_denom=True)
        df["st_depression_hr_ratio"] = _safe_divide(oldpeak, thalach, require_positive_denom=True)
        df["rate_pressure_proxy"] = np.where(thalach.notna() & trestbps.notna(), thalach * trestbps, np.nan)
        return df


class ZAlizadehFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless clinical feature engineer for Z-Alizadeh Sani cohort."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ZAlizadehFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        ldl = pd.to_numeric(df["LDL"], errors="coerce")
        hdl = pd.to_numeric(df["HDL"], errors="coerce")
        tg = pd.to_numeric(df["TG"], errors="coerce")
        neut = pd.to_numeric(df["Neut"], errors="coerce")
        lymph = pd.to_numeric(df["Lymph"], errors="coerce")
        pr = pd.to_numeric(df["PR"], errors="coerce")
        bp = pd.to_numeric(df["BP"], errors="coerce")

        df["atherogenic_ldl_hdl_ratio"] = _safe_divide(ldl, hdl, require_positive_denom=True)
        df["tg_hdl_ratio"] = _safe_divide(tg, hdl, require_positive_denom=True)
        df["friedewald_non_hdl_chol"] = np.where(ldl.notna() & tg.notna(), ldl + (tg / 5.0), np.nan)
        df["neutrophil_lymphocyte_ratio"] = _safe_divide(neut, lymph, require_positive_denom=True)
        df["resting_shock_index"] = _safe_divide(pr, bp, require_positive_denom=True)
        return df


class PTBXLFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless structured ECG feature engineer for PTB-XL + PTB-XL+ Uni-G measurements."""

    LEADS_12: tuple[str, ...] = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
    NON_AVR_LEADS: tuple[str, ...] = ("I", "II", "III", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
    ST80_LEADS: tuple[str, ...] = tuple(f"ST_Amp80ms_{lead}" for lead in LEADS_12)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PTBXLFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "QRS_AxisFront_Global" in df.columns and "T_AxisFront_Global" in df.columns:
            qrs_ax = pd.to_numeric(df["QRS_AxisFront_Global"], errors="coerce")
            t_ax = pd.to_numeric(df["T_AxisFront_Global"], errors="coerce")
            diff = np.abs(qrs_ax - t_ax) % 360.0
            df["frontal_qrs_t_angle_deg"] = np.where(
                qrs_ax.notna() & t_ax.notna(),
                np.minimum(diff, 360.0 - diff),
                np.nan,
            )

        lead_cols = [c for c in self.ST80_LEADS if c in df.columns]
        if lead_cols:
            st_mat = df[lead_cols].apply(pd.to_numeric, errors="coerce")
            df["st80_max_abs_mv"] = st_mat.abs().max(axis=1, skipna=True)
            df["st80_max_elevation_mv"] = st_mat.max(axis=1, skipna=True)
            df["st80_min_depression_mv"] = st_mat.min(axis=1, skipna=True)

        if {"S_Amp_V1", "R_Amp_V5", "R_Amp_V6"}.issubset(df.columns):
            sv1 = pd.to_numeric(df["S_Amp_V1"], errors="coerce").abs()
            rv5 = pd.to_numeric(df["R_Amp_V5"], errors="coerce").abs()
            rv6 = pd.to_numeric(df["R_Amp_V6"], errors="coerce").abs()
            rmax = np.fmax(rv5, rv6)
            df["sokolow_lyon_lvh_mv"] = np.where(sv1.notna() & np.isfinite(rmax), sv1 + rmax, np.nan)

        if {"R_Amp_aVL", "S_Amp_V3"}.issubset(df.columns):
            ravl = pd.to_numeric(df["R_Amp_aVL"], errors="coerce").abs()
            sv3 = pd.to_numeric(df["S_Amp_V3"], errors="coerce").abs()
            df["cornell_lvh_mv"] = np.where(ravl.notna() & sv3.notna(), ravl + sv3, np.nan)

        if {"R_Amp_V5", "R_Amp_V1"}.issubset(df.columns):
            rv5_raw = pd.to_numeric(df["R_Amp_V5"], errors="coerce")
            rv1_raw = pd.to_numeric(df["R_Amp_V1"], errors="coerce")
            df["precordial_r_progression_diff"] = np.where(rv5_raw.notna() & rv1_raw.notna(), rv5_raw - rv1_raw, np.nan)

        t_cols = [f"T_Amp_{lead}" for lead in self.NON_AVR_LEADS if f"T_Amp_{lead}" in df.columns]
        if t_cols:
            t_mat = df[t_cols].apply(pd.to_numeric, errors="coerce")
            any_t = t_mat.notna().any(axis=1)
            df["t_inversion_lead_count"] = np.where(any_t, (t_mat < -0.10).sum(axis=1), np.nan)

        q_cols = [f"Q_Amp_{lead}" for lead in self.NON_AVR_LEADS if f"Q_Amp_{lead}" in df.columns]
        if q_cols:
            q_mat = df[q_cols].apply(pd.to_numeric, errors="coerce")
            df["pathological_q_min_mv"] = q_mat.min(axis=1, skipna=True)

        if {"QT_IntBazett_Global", "QT_IntFramingham_Global"}.issubset(df.columns):
            qtb = pd.to_numeric(df["QT_IntBazett_Global"], errors="coerce")
            qtf = pd.to_numeric(df["QT_IntFramingham_Global"], errors="coerce")
            df["qtc_method_spread_ms"] = np.where(qtb.notna() & qtf.notna(), qtb - qtf, np.nan)

        return df


def export_feature_documentation() -> list[dict[str, Any]]:
    """Return JSON-serializable list of all Phase 3 engineered features."""
    return [asdict(item) for item in ENGINEERED_FEATURE_DOCS]
