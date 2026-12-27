"""Saved model artifact contract exposing unified Phase 5 reliability and inference interfaces."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn


@dataclass
class ShiftGuardModelBundle:
    """Self-contained inference and Phase 5 interface wrapping Phase 3 preprocessor + Phase 4 estimator."""

    task_id: str
    model_name: str
    model_version: str
    preprocessor: Any
    estimator: Any
    raw_input_columns: list[str]
    transformed_feature_names: list[str]
    label_mapping: dict[str, str]
    selected_threshold: float
    score_kind: str  # "probability" | "decision_function" | "none"
    dataset_fingerprint: str
    hyperparameters: dict[str, Any]
    random_seed: int
    selection_status: str  # "selected" | "baseline_candidate"
    probability_calibration_status: str = "uncalibrated_raw_scores_phase5_pending"

    def validate_raw_input(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        """Validate raw dataframe schema or transformed matrix column count before inference."""
        if isinstance(X, pd.DataFrame):
            missing = [c for c in self.raw_input_columns if c not in X.columns]
            if missing:
                raise ValueError(f"Missing required raw clinical input columns: {missing}")
            return X[self.raw_input_columns].copy()
        arr = np.asarray(X)
        if arr.ndim != 2 or arr.shape[1] != len(self.transformed_feature_names):
            raise ValueError(
                f"Expected 2D matrix with {len(self.transformed_feature_names)} transformed features, got shape {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("Pre-transformed matrix contains NaN or Inf values; pass raw DataFrame for preprocessor imputation.")
        return arr

    def _prepare_matrix(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        validated = self.validate_raw_input(X)
        if isinstance(validated, pd.DataFrame):
            return np.asarray(self.preprocessor.transform(validated), dtype=np.float32)
        return np.asarray(validated, dtype=np.float32)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray | None:
        """Return 2-column probabilities if supported by estimator (uncalibrated raw scores)."""
        if not hasattr(self.estimator, "predict_proba"):
            return None
        mat = self._prepare_matrix(X)
        return np.asarray(self.estimator.predict_proba(mat), dtype=float)

    def decision_score(self, X: pd.DataFrame | np.ndarray) -> np.ndarray | None:
        """Return positive-class probability or SVM decision_function score for ranking/abstention."""
        proba = self.predict_proba(X)
        if proba is not None:
            return proba[:, 1]
        if hasattr(self.estimator, "decision_function"):
            mat = self._prepare_matrix(X)
            return np.asarray(self.estimator.decision_function(mat), dtype=float)
        return None

    def predict(self, X: pd.DataFrame | np.ndarray, use_selected_threshold: bool = True) -> np.ndarray:
        """Generate binary predictions using frozen validation threshold when score is available."""
        scores = self.decision_score(X)
        if use_selected_threshold and scores is not None and self.score_kind != "none":
            return (scores >= self.selected_threshold).astype(int)
        mat = self._prepare_matrix(X)
        return np.asarray(self.estimator.predict(mat), dtype=int)

    def get_metadata(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "raw_input_columns": self.raw_input_columns,
            "feature_count": len(self.transformed_feature_names),
            "label_mapping": self.label_mapping,
            "selected_threshold": self.selected_threshold,
            "score_kind": self.score_kind,
            "dataset_fingerprint": self.dataset_fingerprint,
            "hyperparameters": self.hyperparameters,
            "random_seed": self.random_seed,
            "selection_status": self.selection_status,
            "probability_calibration_status": self.probability_calibration_status,
            "research_notice": "Academic research prototype only; uncalibrated and not clinically validated.",
        }


def save_trained_artifact(
    artifact_dir: Path,
    bundle: ShiftGuardModelBundle,
    extra_metadata: dict[str, Any],
) -> Path:
    """Persist serialized ShiftGuardModelBundle + reproducible JSON metadata."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = artifact_dir / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    full_meta = {
        **bundle.get_metadata(),
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dependency_versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        **extra_metadata,
    }
    (artifact_dir / "model_metadata.json").write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
    (artifact_dir / "feature_names.json").write_text(json.dumps(bundle.transformed_feature_names, indent=2), encoding="utf-8")
    (artifact_dir / "label_mapping.json").write_text(json.dumps(bundle.label_mapping, indent=2), encoding="utf-8")
    return bundle_path


def load_trained_artifact(artifact_dir_or_file: Path) -> ShiftGuardModelBundle:
    """Load saved ShiftGuardModelBundle safely in any fresh Python process."""
    p = Path(artifact_dir_or_file)
    bundle_path = p / "model_bundle.joblib" if p.is_dir() else p
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Saved model bundle not found: {bundle_path}")
    return joblib.load(bundle_path)
