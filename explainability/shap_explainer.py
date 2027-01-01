"""Phase 6 SHAP and model-agnostic explainer builder with strict additivity and scale checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import shap
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


def _select_background(X_train: np.ndarray, max_bg: int, random_state: int) -> np.ndarray:
    """Select privacy-conscious representative training background rows (no test data)."""
    X_arr = np.asarray(X_train, dtype=np.float32)
    if len(X_arr) <= max_bg:
        return X_arr.copy()
    rng = np.random.default_rng(random_state)
    idx = np.sort(rng.choice(len(X_arr), size=max_bg, replace=False))
    return X_arr[idx].copy()


def _extract_positive_shap_and_base(
    raw_shap_vals: Any,
    expected_value: Any,
    n_samples: int,
    n_features: int,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP library return shapes across TreeExplainer/LinearExplainer/Permutation versions."""
    if isinstance(raw_shap_vals, list):
        arr = np.asarray(raw_shap_vals[-1], dtype=float)
    else:
        arr = np.asarray(raw_shap_vals, dtype=float)

    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = arr[:, :, 1]
    elif arr.ndim == 1 and n_samples == 1:
        arr = arr.reshape(1, n_features)

    ev = expected_value
    if isinstance(ev, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(ev, dtype=float).ravel()
        base_val = float(ev_arr[-1]) if len(ev_arr) > 1 else float(ev_arr[0])
    else:
        base_val = float(ev)

    if arr.shape != (n_samples, n_features):
        raise ValueError(f"Unexpected SHAP array shape {arr.shape}; expected ({n_samples}, {n_features}).")
    return arr, base_val


@dataclass
class ExplainerAdapter:
    """Picklable explainer state holding training background summary (zero raw PII)."""

    task_id: str
    model_name: str
    explainer_method: str
    explained_output: str
    output_scale: str  # "probability" | "log_odds" | "constant_prior"
    background_reference: np.ndarray
    random_state: int

    def explain_matrix(self, estimator: Any, X: np.ndarray) -> dict[str, Any]:
        """Compute signed attributions, base value, actual model outputs, and additivity residuals."""
        X_mat = np.asarray(X, dtype=np.float32)
        n_samples, n_features = X_mat.shape

        if self.explainer_method == "prior_constant":
            base_p = float(estimator.predict_proba(X_mat[:1])[:, 1][0])
            shap_mat = np.zeros((n_samples, n_features), dtype=float)
            actual = np.full(n_samples, base_p, dtype=float)
            return {
                "shap_values": shap_mat,
                "base_value": base_p,
                "actual_model_outputs": actual,
                "additivity_max_abs_error": 0.0,
                "additivity_mean_abs_error": 0.0,
                "explainer_method": self.explainer_method,
                "explained_output": self.explained_output,
                "output_scale": self.output_scale,
            }

        explainer, method_used, scale_used, actual_out = self._instantiate_runtime_explainer(estimator, X_mat)
        if method_used == "shap_permutation":
            sv_obj = explainer(X_mat, max_evals=max(500, 2 * n_features + 1))
            shap_mat, base_val = _extract_positive_shap_and_base(sv_obj.values, sv_obj.base_values[0], n_samples, n_features)
        else:
            raw_sv = explainer.shap_values(X_mat)
            shap_mat, base_val = _extract_positive_shap_and_base(raw_sv, explainer.expected_value, n_samples, n_features)

        reconstructed = base_val + np.sum(shap_mat, axis=1)
        residuals = np.abs(reconstructed - actual_out)
        return {
            "shap_values": shap_mat,
            "base_value": round(float(base_val), 6),
            "actual_model_outputs": actual_out,
            "additivity_max_abs_error": round(float(np.max(residuals)), 6),
            "additivity_mean_abs_error": round(float(np.mean(residuals)), 6),
            "explainer_method": method_used,
            "explained_output": self.explained_output,
            "output_scale": scale_used,
        }

    def _instantiate_runtime_explainer(self, estimator: Any, X_mat: np.ndarray) -> tuple[Any, str, str, np.ndarray]:
        """Build exact compatible SHAP explainer for the saved estimator."""
        if isinstance(estimator, (RandomForestClassifier, DecisionTreeClassifier, ExtraTreesClassifier)):
            actual = estimator.predict_proba(X_mat)[:, 1].astype(float)
            exp = shap.TreeExplainer(estimator)
            return exp, "shap_tree_explainer", "probability", actual

        if isinstance(estimator, (GradientBoostingClassifier, HistGradientBoostingClassifier)) or (
            XGBClassifier is not None and isinstance(estimator, XGBClassifier)
        ) or type(estimator).__name__ in {"LGBMClassifier", "CatBoostClassifier"}:
            # GBDT/XGBoost/LightGBM/CatBoost TreeExplainer outputs raw log-odds by default
            probs = np.clip(estimator.predict_proba(X_mat)[:, 1], 1e-12, 1.0 - 1e-12)
            actual_logits = np.log(probs / (1.0 - probs))
            try:
                exp = shap.TreeExplainer(estimator)
                return exp, "shap_tree_explainer", "log_odds", actual_logits
            except Exception:
                # Safe fallback to PermutationExplainer on probabilities if SHAP/tree wrapper mismatch
                actual_p = estimator.predict_proba(X_mat)[:, 1].astype(float)
                exp = shap.PermutationExplainer(lambda z: estimator.predict_proba(z)[:, 1], self.background_reference, seed=self.random_state)
                return exp, "shap_permutation", "probability", actual_p

        if isinstance(estimator, LogisticRegression):
            actual_logits = estimator.decision_function(X_mat).astype(float)
            exp = shap.LinearExplainer(estimator, self.background_reference)
            return exp, "shap_linear_explainer", "log_odds", actual_logits

        # Model-agnostic fallback for SVM / CalibratedClassifierCV / Pipelines / Ensembles
        actual_p = estimator.predict_proba(X_mat)[:, 1].astype(float)
        masker = shap.maskers.Independent(
            self.background_reference,
            max_samples=min(15, len(self.background_reference)),
        )
        exp = shap.PermutationExplainer(
            lambda z: estimator.predict_proba(z)[:, 1],
            masker,
            seed=self.random_state,
        )
        return exp, "shap_permutation", "probability", actual_p


def build_explainer_adapter(
    task_id: str,
    model_name: str,
    estimator: Any,
    X_train: np.ndarray,
    background_size: int = 40,
    random_state: int = 42,
) -> ExplainerAdapter:
    """Create configured ExplainerAdapter anchored strictly to training-data background."""
    bg = _select_background(X_train, max_bg=background_size, random_state=random_state)

    if isinstance(estimator, DummyClassifier):
        return ExplainerAdapter(
            task_id=task_id,
            model_name=model_name,
            explainer_method="prior_constant",
            explained_output="class_1_prior_probability",
            output_scale="constant_prior",
            background_reference=bg,
            random_state=random_state,
        )

    if isinstance(estimator, (RandomForestClassifier, DecisionTreeClassifier, ExtraTreesClassifier)):
        method, scale = "shap_tree_explainer", "probability"
    elif (
        isinstance(estimator, (GradientBoostingClassifier, HistGradientBoostingClassifier))
        or (XGBClassifier is not None and isinstance(estimator, XGBClassifier))
        or type(estimator).__name__ in {"LGBMClassifier", "CatBoostClassifier"}
    ):
        method, scale = "shap_tree_explainer", "log_odds"
    elif isinstance(estimator, LogisticRegression):
        method, scale = "shap_linear_explainer", "log_odds"
    else:
        method, scale = "shap_permutation", "probability"

    return ExplainerAdapter(
        task_id=task_id,
        model_name=model_name,
        explainer_method=method,
        explained_output=f"positive_class_1 ({scale})",
        output_scale=scale,
        background_reference=bg,
        random_state=random_state,
    )
