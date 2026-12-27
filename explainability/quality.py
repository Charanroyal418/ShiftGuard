"""Phase 6 explanation quality, additivity, stability, background sensitivity, and masking faithfulness."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from explainability.feature_mapping import group_attributions_to_original
from explainability.shap_explainer import ExplainerAdapter, build_explainer_adapter


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    val = float(spearmanr(a, b).statistic)
    return None if np.isnan(val) else round(val, 4)


def evaluate_explanation_quality(
    task_id: str,
    model_name: str,
    estimator: Any,
    adapter: ExplainerAdapter,
    X_train: np.ndarray,
    X_eval: np.ndarray,
    mapping_table: list[dict[str, Any]],
    background_size: int = 40,
    eval_sample_limit: int = 15,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run quantitative faithfulness, stability, background sensitivity, and runtime checks."""
    rng = np.random.default_rng(random_state)
    X_sub = np.asarray(X_eval[: min(eval_sample_limit, len(X_eval))], dtype=np.float32)

    t0 = time.perf_counter()
    res_1 = adapter.explain_matrix(estimator, X_sub)
    runtime_sec = round(time.perf_counter() - t0, 4)
    sv1 = res_1["shap_values"]

    # 1. Repeated explanation determinism
    res_repeat = adapter.explain_matrix(estimator, X_sub)
    repeat_max_diff = round(float(np.max(np.abs(sv1 - res_repeat["shap_values"]))), 9)

    # 2. Grouped attribution conservation check on first 5 samples
    max_group_diff = 0.0
    for i in range(min(5, len(X_sub))):
        grp = group_attributions_to_original(sv1[i], mapping_table)
        max_group_diff = max(max_group_diff, float(grp["grouping_conservation_diff"]))

    # 3. Background sample sensitivity (seed=42 vs seed=99 on X_train)
    adapter_alt = build_explainer_adapter(
        task_id, model_name, estimator, X_train, background_size=background_size, random_state=random_state + 57
    )
    sv_alt = adapter_alt.explain_matrix(estimator, X_sub)["shap_values"]
    bg_corrs = [c for i in range(len(X_sub)) if (c := _safe_spearman(sv1[i], sv_alt[i])) is not None]
    mean_bg_spearman = round(float(np.mean(bg_corrs)), 4) if bg_corrs else None

    # 4. Small input perturbation stability (0.02 SD standardized jitter on continuous transformed cols)
    jitter = rng.normal(0.0, 0.02, size=X_sub.shape).astype(np.float32)
    X_jit = X_sub + jitter
    sv_jit = adapter.explain_matrix(estimator, X_jit)["shap_values"]
    jit_corrs = [c for i in range(len(X_sub)) if (c := _safe_spearman(sv1[i], sv_jit[i])) is not None]
    mean_jit_spearman = round(float(np.mean(jit_corrs)), 4) if jit_corrs else None

    # 5. Top-k feature masking faithfulness check (mask top-3 positively contributing features to train median=0.0)
    mask_drops: list[float] = []
    probs_orig = estimator.predict_proba(X_sub)[:, 1]
    X_masked_top3 = X_sub.copy()
    top_k = min(3, X_sub.shape[1])
    for i in range(len(X_sub)):
        pos_order = np.argsort(-sv1[i])[:top_k]
        X_masked_top3[i, pos_order] = 0.0  # Standardized train median
    probs_masked = estimator.predict_proba(X_masked_top3)[:, 1]
    mask_drops = (probs_orig - probs_masked).tolist()

    # Also test masking bottom-3 least contributing features as a control comparison
    X_masked_bot3 = X_sub.copy()
    for i in range(len(X_sub)):
        bot_order = np.argsort(np.abs(sv1[i]))[:top_k]
        X_masked_bot3[i, bot_order] = 0.0
    probs_bot = estimator.predict_proba(X_masked_bot3)[:, 1]
    bot_abs_shift = float(np.mean(np.abs(probs_orig - probs_bot)))

    return {
        "n_evaluated": int(len(X_sub)),
        "explainer_method": res_1["explainer_method"],
        "output_scale": res_1["output_scale"],
        "runtime_total_sec": runtime_sec,
        "runtime_ms_per_sample": round((runtime_sec / max(len(X_sub), 1)) * 1000.0, 3),
        "additivity_max_abs_error": res_1["additivity_max_abs_error"],
        "additivity_mean_abs_error": res_1["additivity_mean_abs_error"],
        "grouped_conservation_max_diff": round(max_group_diff, 9),
        "repeated_stability_max_diff": repeat_max_diff,
        "background_sensitivity_mean_spearman": mean_bg_spearman,
        "perturbation_stability_mean_spearman": mean_jit_spearman,
        "faithfulness_top3_pos_mask_mean_prob_drop": round(float(np.mean(mask_drops)), 4),
        "faithfulness_bottom3_control_abs_prob_shift": round(bot_abs_shift, 4),
        "limitations": [
            "Standardized zero masking approximates feature absence via training median; not a clinical counterfactual.",
            "TreeExplainer on correlated clinical variables does not represent causal intervention.",
        ],
    }
