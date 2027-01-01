"""Reusable Phase 5 reliability inference engine (fresh-process loading, zero retraining)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from data_processing.pipeline_utils import coerce_raw_df_to_fitted_schema
from model_training.artifacts import ShiftGuardModelBundle, load_trained_artifact
from model_training.task_registry import get_task_spec
from reliability_experiments.calibration import BinaryCalibrator
from reliability_experiments.conformal import BinarySplitConformalCalibrator
from reliability_experiments.ood import OODDetectorBundle, assess_raw_input_quality
from reliability_experiments.uncertainty import binary_predictive_entropy, compute_native_ensemble_uncertainty


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DISCLAIMER = (
    "Academic research prototype only — NOT clinically validated. Do not use to rule out acute myocardial "
    "infarction, diagnose panic attacks, or delay emergency medical evaluation."
)


@dataclass
class TaskReliabilityArtifacts:
    """Loaded Phase 4 model bundle + Phase 5 calibrator, OOD detector, conformal & policy."""

    task_id: str
    model_bundle: ShiftGuardModelBundle
    calibrator: BinaryCalibrator
    ood_detector: OODDetectorBundle
    conformal_calibrator: BinarySplitConformalCalibrator | None
    policy: dict[str, Any]


def save_reliability_artifacts(
    reliability_dir: Path,
    calibrator: BinaryCalibrator,
    ood_detector: OODDetectorBundle,
    conformal: BinarySplitConformalCalibrator | None,
    policy: dict[str, Any],
) -> Path:
    """Persist Phase 5 calibrator, OOD detector, conformal predictor, and policy JSON."""
    reliability_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrator, reliability_dir / "calibrator.joblib")
    joblib.dump(ood_detector, reliability_dir / "ood_detector.joblib")
    if conformal is not None:
        joblib.dump(conformal, reliability_dir / "conformal.joblib")
    policy_path = reliability_dir / "reliability_policy.json"
    policy_path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    return reliability_dir


def load_task_reliability_artifacts(
    task_id: str,
    saved_models_dir: Path | None = None,
) -> TaskReliabilityArtifacts:
    """Load saved Phase 4 model + Phase 5 reliability artifacts cleanly without retraining."""
    root = saved_models_dir or (PROJECT_ROOT / "saved_models")
    task_root = root / task_id
    sel_dir = task_root / "selected_model"
    rel_dir = task_root / "reliability"

    model_bundle = load_trained_artifact(sel_dir)
    cal_path = rel_dir / "calibrator.joblib"
    ood_path = rel_dir / "ood_detector.joblib"
    pol_path = rel_dir / "reliability_policy.json"
    conf_path = rel_dir / "conformal.joblib"

    for req in (cal_path, ood_path, pol_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing Phase 5 reliability artifact '{req}' for task '{task_id}'.")

    calibrator = joblib.load(cal_path)
    ood_detector = joblib.load(ood_path)
    policy = json.loads(pol_path.read_text(encoding="utf-8"))
    conformal = joblib.load(conf_path) if conf_path.is_file() else None

    return TaskReliabilityArtifacts(
        task_id=task_id,
        model_bundle=model_bundle,
        calibrator=calibrator,
        ood_detector=ood_detector,
        conformal_calibrator=conformal,
        policy=policy,
    )


class ReliabilityEngine:
    """Backend-ready inference interface returning structured, JSON-serializable reliability decisions."""

    def __init__(self, saved_models_dir: Path | None = None) -> None:
        self.saved_models_dir = Path(saved_models_dir) if saved_models_dir else (PROJECT_ROOT / "saved_models")
        self._cache: dict[str, TaskReliabilityArtifacts] = {}

    def _get_artifacts(self, task_id: str) -> TaskReliabilityArtifacts:
        if task_id not in self._cache:
            self._cache[task_id] = load_task_reliability_artifacts(task_id, self.saved_models_dir)
        return self._cache[task_id]

    def _unsupported_response(self, task_id: str, reason_code: str, detail: str) -> dict[str, Any]:
        return {
            "task_id": task_id,
            "model_version": None,
            "policy_version": None,
            "prediction_status": "UNSUPPORTED_TASK",
            "predicted_class": None,
            "predicted_label": None,
            "calibrated_probability": None,
            "raw_score": None,
            "uncertainty_score": None,
            "uncertainty_nats": None,
            "ood_score": None,
            "conformal_prediction_set": None,
            "input_quality_status": "NOT_APPLICABLE",
            "abstention_reasons": [reason_code],
            "detail": detail,
            "research_disclaimer": RESEARCH_DISCLAIMER,
        }

    def predict(
        self,
        task_id: str,
        input_data: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Run reliability-aware single-record or batch inference with strict abstention policies."""
        is_single = isinstance(input_data, dict)

        try:
            spec = get_task_spec(task_id)
        except KeyError:
            resp = self._unsupported_response(task_id, "TASK_NOT_SUPPORTED", f"Unknown task_id '{task_id}'.")
            return resp if is_single else [resp]

        if spec.status in {"blocked_clinical_data_required", "deferred"}:
            code = "UNSUPPORTED_MODALITY" if spec.status == "deferred" else "TASK_NOT_SUPPORTED"
            resp = self._unsupported_response(task_id, code, spec.blocker_details)
            return resp if is_single else [resp]

        artifacts = self._get_artifacts(task_id)
        bundle = artifacts.model_bundle
        pol = artifacts.policy
        raw_cols = bundle.raw_input_columns

        df = pd.DataFrame([input_data] if is_single else input_data)
        if df.empty:
            return [] if not is_single else self._unsupported_response(task_id, "INVALID_INPUT", "Empty input record.")

        # 1. Schema check
        missing_cols = [c for c in raw_cols if c not in df.columns]
        if missing_cols:
            out = [
                {
                    "task_id": task_id,
                    "model_version": bundle.model_version,
                    "policy_version": pol.get("policy_version"),
                    "prediction_status": "INVALID_INPUT",
                    "predicted_class": None,
                    "predicted_label": None,
                    "calibrated_probability": None,
                    "raw_score": None,
                    "uncertainty_score": None,
                    "uncertainty_nats": None,
                    "ood_score": None,
                    "conformal_prediction_set": None,
                    "input_quality_status": "INVALID_SCHEMA",
                    "abstention_reasons": ["MISSING_REQUIRED_FEATURES"],
                    "detail": f"Missing required columns: {missing_cols}",
                    "research_disclaimer": RESEARCH_DISCLAIMER,
                }
                for _ in range(len(df))
            ]
            return out[0] if is_single else out

        # 2. Input quality & signal checks
        qual_list = assess_raw_input_quality(
            df,
            raw_cols,
            task_id=task_id,
            max_missing_fraction=float(pol.get("max_missing_fraction_allowed", 0.35)),
            max_ecg_noise_flags=int(pol.get("max_ecg_noise_flags_allowed", 2)),
        )

        # 3. Preprocess ONLY non-INVALID rows through frozen Phase 3 preprocessor -> model -> calibrator -> OOD
        valid_indices = [i for i, q in enumerate(qual_list) if "INVALID_INPUT" not in q["quality_reasons"]]
        cal_probs_by_idx: dict[int, float] = {}
        raw_scores_by_idx: dict[int, float] = {}
        ent_norm_by_idx: dict[int, float] = {}
        ent_nats_by_idx: dict[int, float] = {}
        ens_std_by_idx: dict[int, float] = {}
        ens_disagree_by_idx: dict[int, float] = {}
        ood_dist_by_idx: dict[int, float] = {}
        iso_score_by_idx: dict[int, float] = {}
        ood_maha_flag_by_idx: dict[int, bool] = {}
        ood_iso_flag_by_idx: dict[int, bool] = {}
        ood_severe_flag_by_idx: dict[int, bool] = {}
        ood_flag_by_idx: dict[int, bool] = {}
        conformal_by_idx: dict[int, list[int]] = {}

        if valid_indices:
            df_valid = coerce_raw_df_to_fitted_schema(df.iloc[valid_indices][raw_cols], bundle.preprocessor)
            X_t = np.asarray(bundle.preprocessor.transform(df_valid), dtype=np.float32)
            proba_mat = bundle.predict_proba(X_t)
            raw_scores = proba_mat[:, 1] if proba_mat is not None else bundle.decision_score(X_t)
            cal_probs = artifacts.calibrator.predict_positive_proba(raw_scores) if raw_scores is not None else None
            unc = binary_predictive_entropy(cal_probs) if cal_probs is not None else None
            native_ens = compute_native_ensemble_uncertainty(bundle.estimator, X_t)
            ood_out = artifacts.ood_detector.detect(X_t)
            conformal_sets = (
                artifacts.conformal_calibrator.predict_sets(cal_probs)["prediction_sets"]
                if artifacts.conformal_calibrator is not None and cal_probs is not None
                else None
            )
            for pos_idx, orig_i in enumerate(valid_indices):
                if raw_scores is not None:
                    raw_scores_by_idx[orig_i] = float(raw_scores[pos_idx])
                if cal_probs is not None:
                    cal_probs_by_idx[orig_i] = float(cal_probs[pos_idx])
                if unc is not None:
                    ent_norm_by_idx[orig_i] = float(unc["entropy_norm"][pos_idx])
                    ent_nats_by_idx[orig_i] = float(unc["entropy_nats"][pos_idx])
                if native_ens is not None:
                    ens_std_by_idx[orig_i] = float(native_ens["ensemble_std"][pos_idx])
                    ens_disagree_by_idx[orig_i] = float(native_ens["ensemble_disagreement_rate"][pos_idx])
                ood_dist_by_idx[orig_i] = float(ood_out["mahalanobis_distance"][pos_idx])
                iso_score_by_idx[orig_i] = float(ood_out["isolation_forest_score"][pos_idx])
                ood_maha_flag_by_idx[orig_i] = bool(ood_out["is_ood_mahalanobis"][pos_idx])
                ood_iso_flag_by_idx[orig_i] = bool(ood_out["is_ood_isolation_forest"][pos_idx])
                ood_severe_flag_by_idx[orig_i] = bool(ood_out.get("is_ood_severe_mahalanobis", np.zeros(len(valid_indices), dtype=bool))[pos_idx])
                ood_flag_by_idx[orig_i] = bool(ood_out["is_ood_combined"][pos_idx])
                if conformal_sets is not None:
                    conformal_by_idx[orig_i] = conformal_sets[pos_idx]

        ent_thr = float(pol.get("entropy_threshold_norm", 1.0))
        dec_thr = float(pol.get("decision_threshold", bundle.selected_threshold))
        maha_thr = float(artifacts.ood_detector.mahalanobis_threshold)
        iso_thr = float(getattr(artifacts.ood_detector, "iso_threshold", pol.get("ood_isolation_forest_threshold", 0.0)))
        max_miss_thr = float(pol.get("max_missing_fraction_allowed", 0.35))

        responses: list[dict[str, Any]] = []
        for i in range(len(df)):
            q_info = qual_list[i]
            reasons = list(q_info["quality_reasons"])

            if "INVALID_INPUT" in reasons:
                responses.append(
                    {
                        "task_id": task_id,
                        "model_name": bundle.model_name,
                        "model_version": bundle.model_version,
                        "policy_version": pol.get("policy_version"),
                        "calibration_method": pol.get("calibration_method"),
                        "prediction_status": "INVALID_INPUT",
                        "predicted_class": None,
                        "predicted_label": None,
                        "calibrated_probability": None,
                        "raw_score": None,
                        "uncertainty_score": None,
                        "uncertainty_nats": None,
                        "ensemble_std": None,
                        "ensemble_disagreement_rate": None,
                        "ood_score": None,
                        "isolation_forest_score": None,
                        "ood_details": {
                            "mahalanobis_distance": None,
                            "mahalanobis_threshold": round(maha_thr, 6),
                            "isolation_forest_score": None,
                            "isolation_forest_threshold": round(iso_thr, 6),
                            "is_ood_mahalanobis": False,
                            "is_ood_isolation_forest": False,
                            "is_ood_severe_mahalanobis": False,
                            "is_ood_combined": False,
                        },
                        "conformal_prediction_set": None,
                        "input_quality_status": q_info["input_quality_status"],
                        "missing_fraction": q_info.get("missing_fraction"),
                        "missing_count": q_info.get("missing_count"),
                        "expected_feature_count": q_info.get("expected_feature_count"),
                        "missing_features": q_info.get("missing_features", []),
                        "thresholds": {
                            "decision_threshold": dec_thr,
                            "entropy_threshold_norm": ent_thr,
                            "ood_mahalanobis_threshold": round(maha_thr, 6),
                            "ood_isolation_forest_threshold": round(iso_thr, 6),
                            "max_missing_fraction_allowed": max_miss_thr,
                        },
                        "abstention_reasons": reasons,
                        "detail": "Physiologically impossible or malformed input values detected; prediction withheld.",
                        "research_disclaimer": RESEARCH_DISCLAIMER,
                    }
                )
                continue

            if i in ent_norm_by_idx and round(ent_norm_by_idx[i], 6) > round(ent_thr, 6):
                reasons.append("HIGH_UNCERTAINTY")
            if ood_flag_by_idx.get(i, False):
                reasons.append("OOD_DETECTED")

            reasons = list(dict.fromkeys(reasons))
            abstained = len(reasons) > 0

            # Never emit a class or misleading accepted probability when abstained
            cal_p_i = None if abstained else (round(cal_probs_by_idx[i], 6) if i in cal_probs_by_idx else None)
            raw_s_i = None if abstained else (round(raw_scores_by_idx[i], 6) if i in raw_scores_by_idx else None)
            pred_cls = None if abstained or cal_p_i is None else int(cal_p_i >= dec_thr)
            pred_lbl = bundle.label_mapping.get(str(pred_cls)) if pred_cls is not None else None

            responses.append(
                {
                    "task_id": task_id,
                    "model_name": bundle.model_name,
                    "model_version": bundle.model_version,
                    "policy_version": pol.get("policy_version"),
                    "calibration_method": pol.get("calibration_method"),
                    "prediction_status": "ABSTAINED" if abstained else "ACCEPTED",
                    "predicted_class": pred_cls,
                    "predicted_label": pred_lbl,
                    "calibrated_probability": cal_p_i,
                    "raw_score": raw_s_i,
                    "uncertainty_score": round(ent_norm_by_idx[i], 6) if i in ent_norm_by_idx else None,
                    "uncertainty_nats": round(ent_nats_by_idx[i], 6) if i in ent_nats_by_idx else None,
                    "ensemble_std": round(ens_std_by_idx[i], 6) if i in ens_std_by_idx else None,
                    "ensemble_disagreement_rate": round(ens_disagree_by_idx[i], 6) if i in ens_disagree_by_idx else None,
                    "ood_score": round(ood_dist_by_idx[i], 6) if i in ood_dist_by_idx else None,
                    "isolation_forest_score": round(iso_score_by_idx[i], 6) if i in iso_score_by_idx else None,
                    "ood_details": {
                        "mahalanobis_distance": round(ood_dist_by_idx[i], 6) if i in ood_dist_by_idx else None,
                        "mahalanobis_threshold": round(maha_thr, 6),
                        "isolation_forest_score": round(iso_score_by_idx[i], 6) if i in iso_score_by_idx else None,
                        "isolation_forest_threshold": round(iso_thr, 6),
                        "is_ood_mahalanobis": ood_maha_flag_by_idx.get(i, False),
                        "is_ood_isolation_forest": ood_iso_flag_by_idx.get(i, False),
                        "is_ood_severe_mahalanobis": ood_severe_flag_by_idx.get(i, False),
                        "is_ood_combined": ood_flag_by_idx.get(i, False),
                    },
                    "conformal_prediction_set": None if abstained else conformal_by_idx.get(i),
                    "input_quality_status": q_info["input_quality_status"],
                    "missing_fraction": q_info.get("missing_fraction"),
                    "missing_count": q_info.get("missing_count"),
                    "expected_feature_count": q_info.get("expected_feature_count"),
                    "missing_features": q_info.get("missing_features", []),
                    "thresholds": {
                        "decision_threshold": dec_thr,
                        "entropy_threshold_norm": ent_thr,
                        "ood_mahalanobis_threshold": round(maha_thr, 6),
                        "ood_isolation_forest_threshold": round(iso_thr, 6),
                        "max_missing_fraction_allowed": max_miss_thr,
                    },
                    "abstention_reasons": reasons,
                    "detail": (
                        "Passed research reliability checks (does NOT imply medical correctness)."
                        if not abstained
                        else f"Abstained due to: {', '.join(reasons)}"
                    ),
                    "research_disclaimer": RESEARCH_DISCLAIMER,
                }
            )

        return responses[0] if is_single else responses
