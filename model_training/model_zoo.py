"""Phase 4 model zoo: baseline estimators, hyperparameter spaces (quick/full), and metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    family: str
    why_selected: str
    preprocessing_requirements: str
    limitations: str
    supports_predict_proba: bool
    supports_decision_function: bool
    supports_class_weight: bool


MODEL_SPECS: dict[str, ModelSpec] = {
    "dummy": ModelSpec(
        model_name="dummy",
        family="Baseline Reference",
        why_selected="Majority/prior baseline floor verifying genuine predictive signal above class prevalence.",
        preprocessing_requirements="Accepts numeric matrix; ignores feature scaling.",
        limitations="Zero discriminative power (ROC-AUC ~ 0.50); predicts constant majority class.",
        supports_predict_proba=True,
        supports_decision_function=False,
        supports_class_weight=False,
    ),
    "logistic_regression": ModelSpec(
        model_name="logistic_regression",
        family="Linear Model",
        why_selected="Interpretable clinical log-odds baseline robust on small tabular medical cohorts.",
        preprocessing_requirements="Requires median imputation, one-hot encoding, and standardized numerical features (supplied by Phase 3 pipeline).",
        limitations="Linear decision boundary cannot directly capture nonlinear feature interactions without basis expansion.",
        supports_predict_proba=True,
        supports_decision_function=True,
        supports_class_weight=True,
    ),
    "decision_tree": ModelSpec(
        model_name="decision_tree",
        family="Tree Model",
        why_selected="Simple nonlinear rule-based baseline highlighting interpretable clinical threshold splits.",
        preprocessing_requirements="Requires imputed numeric/encoded matrix; invariant to monotonic scaling.",
        limitations="High variance on small datasets unless strictly depth-regularized.",
        supports_predict_proba=True,
        supports_decision_function=False,
        supports_class_weight=True,
    ),
    "random_forest": ModelSpec(
        model_name="random_forest",
        family="Bagged Ensemble",
        why_selected="Variance-reducing ensemble resilient to correlated features and nonlinear clinical patterns.",
        preprocessing_requirements="Requires imputed numeric/encoded features; insensitive to feature scaling.",
        limitations="Out-of-box probabilities can be under-confident; depth/leaf limits needed on tiny cohorts.",
        supports_predict_proba=True,
        supports_decision_function=False,
        supports_class_weight=True,
    ),
    "svm_rbf": ModelSpec(
        model_name="svm_rbf",
        family="Kernel Method",
        why_selected="Maximum-margin nonlinear RBF kernel baseline aligned with ShiftGuard kernel reliability research.",
        preprocessing_requirements="Strictly requires standardized features and one-hot encoding.",
        limitations="Quadratic/cubic scaling with large n (>10k rows); Platt probabilities via internal CV are uncalibrated out-of-distribution.",
        supports_predict_proba=True,
        supports_decision_function=True,
        supports_class_weight=True,
    ),
    "linear_svc_calibrated": ModelSpec(
        model_name="linear_svc_calibrated",
        family="Kernel / Linear Margin",
        why_selected="O(n) linear maximum-margin classifier wrapped with CV sigmoid calibration for 21k-record PTB-XL ECG screening.",
        preprocessing_requirements="Requires standardized numerical features.",
        limitations="Linear margin only; assumes roughly linear separability across engineered ECG interval/ST amplitudes.",
        supports_predict_proba=True,
        supports_decision_function=False,
        supports_class_weight=True,
    ),
    "gradient_boosting": ModelSpec(
        model_name="gradient_boosting",
        family="Boosted Ensemble",
        why_selected="Sequential residual tree boosting strong on structured medium/small tabular datasets.",
        preprocessing_requirements="Requires imputed numeric/encoded matrix.",
        limitations="Sensitive to small-sample noise if learning_rate/n_estimators are unregularized; slower than HistGB on >10k rows.",
        supports_predict_proba=True,
        supports_decision_function=True,
        supports_class_weight=False,
    ),
    "hist_gradient_boosting": ModelSpec(
        model_name="hist_gradient_boosting",
        family="Histogram Boosted Ensemble",
        why_selected="Fast histogram-based gradient boosting tailored to large 17k x 160 ECG feature tables.",
        preprocessing_requirements="Requires imputed numeric/encoded matrix.",
        limitations="Histogram binning can smooth subtle continuous tail splits.",
        supports_predict_proba=True,
        supports_decision_function=True,
        supports_class_weight=True,
    ),
    "xgboost": ModelSpec(
        model_name="xgboost",
        family="Regularized Gradient Boosting",
        why_selected="L1/L2-regularized gradient boosted trees providing strong tabular and structured ECG discrimination.",
        preprocessing_requirements="Requires numeric array; supports regularized depth and subsampling.",
        limitations="Requires careful shallow-depth regularization on n=212 tabular cohorts to avoid overfitting.",
        supports_predict_proba=True,
        supports_decision_function=False,
        supports_class_weight=False,
    ),
}


def build_estimator(
    model_name: str,
    random_state: int = 42,
    class_weight: str | None = None,
    scale_pos_weight: float = 1.0,
) -> Any:
    """Instantiate an unfitted sklearn/XGBoost estimator with fixed random seed."""
    if model_name == "dummy":
        return DummyClassifier(strategy="prior")
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=random_state, class_weight=class_weight)
    if model_name == "decision_tree":
        return DecisionTreeClassifier(random_state=random_state, class_weight=class_weight)
    if model_name == "random_forest":
        return RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight=class_weight, n_jobs=2)
    if model_name == "svm_rbf":
        return SVC(kernel="rbf", probability=True, random_state=random_state, class_weight=class_weight)
    if model_name == "linear_svc_calibrated":
        base = LinearSVC(random_state=random_state, class_weight=class_weight, max_iter=2000, tol=1e-3)
        return CalibratedClassifierCV(estimator=base, cv=2, method="sigmoid")
    if model_name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=random_state)
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=random_state, class_weight=class_weight)
    if model_name == "xgboost":
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost is not installed in the active environment.")
        return XGBClassifier(
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=4,
            scale_pos_weight=scale_pos_weight,
            verbosity=0,
        )
    raise ValueError(f"Unsupported model_name '{model_name}'.")


def get_param_grid(model_name: str, mode: str = "quick", is_large_dataset: bool = False) -> dict[str, list[Any]]:
    """Return bounded, laptop-friendly hyperparameter search grids for quick or full tuning modes."""
    if mode not in {"quick", "full"}:
        raise ValueError(f"Invalid mode '{mode}'; expected 'quick' or 'full'.")

    if model_name == "dummy":
        return {"strategy": ["prior"]}

    if model_name == "logistic_regression":
        if mode == "quick":
            return {"C": [0.1, 1.0, 5.0]}
        return {"C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0], "solver": ["lbfgs", "liblinear"]}

    if model_name == "decision_tree":
        if mode == "quick":
            return {"max_depth": [3, 5], "min_samples_leaf": [5, 10]}
        return {"max_depth": [2, 3, 4, 6, 8], "min_samples_leaf": [2, 5, 10, 15], "criterion": ["gini", "entropy"]}

    if model_name == "random_forest":
        if is_large_dataset and mode == "quick":
            return {"n_estimators": [100], "max_depth": [8, 14], "min_samples_leaf": [5]}
        n_est = [120] if is_large_dataset else [150, 250]
        if mode == "quick":
            return {"n_estimators": n_est[:1], "max_depth": [4, 8, None], "min_samples_leaf": [2, 5]}
        return {"n_estimators": [150, 300], "max_depth": [4, 6, 10, None], "min_samples_leaf": [1, 3, 6]}

    if model_name == "svm_rbf":
        if mode == "quick":
            return {"C": [0.5, 1.0, 5.0], "gamma": ["scale", 0.05]}
        return {"C": [0.1, 0.5, 1.0, 5.0, 10.0], "gamma": ["scale", "auto", 0.01, 0.05, 0.1]}

    if model_name == "linear_svc_calibrated":
        if mode == "quick":
            return {"estimator__C": [0.1, 1.0]}
        return {"estimator__C": [0.01, 0.1, 1.0, 5.0]}

    if model_name == "gradient_boosting":
        if mode == "quick":
            return {"n_estimators": [80, 150], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]}
        return {"n_estimators": [80, 150, 250], "learning_rate": [0.03, 0.05, 0.1], "max_depth": [2, 3, 4], "subsample": [0.8, 1.0]}

    if model_name == "hist_gradient_boosting":
        if mode == "quick":
            return {"max_iter": [120], "learning_rate": [0.08], "max_depth": [4, 6]}
        return {"max_iter": [120, 220], "learning_rate": [0.03, 0.07, 0.1], "max_depth": [4, 6, 8], "min_samples_leaf": [20, 40]}

    if model_name == "xgboost":
        if is_large_dataset:
            if mode == "quick":
                return {"n_estimators": [120], "max_depth": [4, 6], "learning_rate": [0.08], "subsample": [0.8]}
            return {"n_estimators": [150, 250], "max_depth": [4, 6, 8], "learning_rate": [0.03, 0.07, 0.1], "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]}
        if mode == "quick":
            return {"n_estimators": [80, 140], "max_depth": [2, 4], "learning_rate": [0.05, 0.1]}
        return {"n_estimators": [80, 150, 250], "max_depth": [2, 3, 5], "learning_rate": [0.03, 0.05, 0.1], "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]}

    raise ValueError(f"No grid defined for '{model_name}'.")
