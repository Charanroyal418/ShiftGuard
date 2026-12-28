"""Phase 6 global model interpretation (mean |SHAP|, permutation importance, native importance, PDP/ICE)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.inspection import partial_dependence, permutation_importance

from explainability.feature_mapping import group_attributions_to_original
from explainability.shap_explainer import ExplainerAdapter


def compute_global_explanations(
    estimator: Any,
    adapter: ExplainerAdapter,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    transformed_names: list[str],
    mapping_table: list[dict[str, Any]],
    max_samples: int = 100,
    perm_repeats: int = 4,
    compute_pdp: bool = True,
    top_k: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute global SHAP (transformed & grouped), permutation, native importances, and PDP/ICE."""
    rng = np.random.default_rng(random_state)
    X_arr = np.asarray(X_eval, dtype=np.float32)
    y_arr = np.asarray(y_eval, dtype=int)

    if len(X_arr) > max_samples:
        idx = np.sort(rng.choice(len(X_arr), size=max_samples, replace=False))
        X_sub = X_arr[idx]
        y_sub = y_arr[idx]
    else:
        X_sub = X_arr
        y_sub = y_arr

    # Keep high-dimensional PermutationExplainer tractable for ensembles while faithful to model probabilities
    if adapter.explainer_method == "shap_permutation" and X_sub.shape[1] > 80 and len(X_sub) > 20:
        X_shap = X_sub[:20]
    else:
        X_shap = X_sub

    # 1. SHAP global values
    shap_out = adapter.explain_matrix(estimator, X_shap)
    shap_mat = shap_out["shap_values"]
    mean_abs_shap_t = np.mean(np.abs(shap_mat), axis=0)

    # Group |SHAP| per original feature cleanly (summing transformed contributions within each original feature per sample first!)
    grouped_abs_accum: dict[str, list[float]] = {}
    for row_sv in shap_mat:
        grp = group_attributions_to_original(row_sv, mapping_table)
        for item in grp["ranked_features"]:
            grouped_abs_accum.setdefault(item["feature"], []).append(abs(float(item["contribution"])))

    grouped_shap_ranking = [
        {"feature": fname, "mean_abs_shap": round(float(np.mean(vals)), 6)}
        for fname, vals in grouped_abs_accum.items()
    ]
    grouped_shap_ranking.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # 2. Permutation importance on held-out eval subset (ROC-AUC when both classes present)
    scoring = "roc_auc" if len(np.unique(y_sub)) == 2 else "accuracy"
    perm_res = permutation_importance(
        estimator,
        X_sub,
        y_sub,
        scoring=scoring,
        n_repeats=perm_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    perm_means = perm_res.importances_mean

    # Group permutation importance by summing constituent transformed drops per original feature
    perm_grouped: dict[str, float] = {}
    for entry, pval in zip(mapping_table, perm_means):
        orig = entry["original_feature"]
        perm_grouped[orig] = perm_grouped.get(orig, 0.0) + float(pval)

    # 3. Native model importance where supported
    native_vec: np.ndarray | None = None
    native_kind = "unavailable"
    if hasattr(estimator, "feature_importances_"):
        native_vec = np.asarray(estimator.feature_importances_, dtype=float)
        native_kind = "tree_gini_or_gain_importance"
    elif hasattr(estimator, "coef_"):
        native_vec = np.abs(np.asarray(estimator.coef_, dtype=float).ravel())
        native_kind = "abs_linear_log_odds_coefficient"

    # Build transformed feature ranking comparison
    transformed_table = []
    for idx, tname in enumerate(transformed_names):
        transformed_table.append(
            {
                "transformed_feature": tname,
                "original_feature": mapping_table[idx]["original_feature"],
                "mean_abs_shap": round(float(mean_abs_shap_t[idx]), 6),
                "permutation_importance": round(float(perm_means[idx]), 6),
                "native_importance": round(float(native_vec[idx]), 6) if native_vec is not None else None,
            }
        )
    transformed_table.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # Merge original feature importance comparison
    perm_map = {k: round(v, 6) for k, v in perm_grouped.items()}
    grouped_combined = []
    for row in grouped_shap_ranking:
        fname = row["feature"]
        grouped_combined.append(
            {
                "feature": fname,
                "mean_abs_shap": row["mean_abs_shap"],
                "permutation_importance_sum": perm_map.get(fname, 0.0),
            }
        )

    # Spearman agreement & Top-5 Jaccard overlap (SHAP vs Permutation)
    shap_t_arr = mean_abs_shap_t
    perm_t_arr = perm_means
    sp_shap_perm = (
        round(float(spearmanr(shap_t_arr, perm_t_arr).statistic), 4)
        if np.std(shap_t_arr) > 1e-12 and np.std(perm_t_arr) > 1e-12
        else None
    )
    top5_shap = {r["transformed_feature"] for r in transformed_table[:5]}
    top5_perm = {r["transformed_feature"] for r in sorted(transformed_table, key=lambda x: x["permutation_importance"], reverse=True)[:5]}
    jaccard_top5 = round(len(top5_shap & top5_perm) / max(len(top5_shap | top5_perm), 1), 4)

    sp_shap_native = None
    if native_vec is not None and np.std(shap_t_arr) > 1e-12 and np.std(native_vec) > 1e-12:
        sp_shap_native = round(float(spearmanr(shap_t_arr, native_vec).statistic), 4)

    # 4. Partial Dependence + ICE curves for top 2 continuous/numeric scaled features
    pdp_data: list[dict[str, Any]] = []
    if compute_pdp:
        numeric_indices = [
            idx
            for idx, m in enumerate(mapping_table)
            if m["component_type"] in {"scaled_numeric", "engineered_numeric"}
            and len(np.unique(X_sub[:, idx])) >= 5
        ]
        numeric_indices.sort(key=lambda idx: float(mean_abs_shap_t[idx]), reverse=True)
        for f_idx in numeric_indices[:2]:
            try:
                pd_res = partial_dependence(
                    estimator,
                    X_sub,
                    features=[f_idx],
                    kind="both",
                    grid_resolution=15,
                )
                pdp_data.append(
                    {
                        "feature_index": int(f_idx),
                        "transformed_feature": transformed_names[f_idx],
                        "original_feature": mapping_table[f_idx]["original_feature"],
                        "grid_values": [round(float(v), 4) for v in pd_res["grid_values"][0]],
                        "average": [round(float(v), 5) for v in pd_res["average"][0]],
                        "individual": np.asarray(pd_res["individual"][0][: min(20, len(X_sub))], dtype=float).tolist(),
                    }
                )
            except Exception:
                pass

    return {
        "n_eval_samples": int(len(X_sub)),
        "permutation_scoring": scoring,
        "explainer_method": shap_out["explainer_method"],
        "output_scale": shap_out["output_scale"],
        "native_importance_kind": native_kind,
        "agreement_metrics": {
            "shap_vs_permutation_spearman": sp_shap_perm,
            "shap_vs_permutation_top5_jaccard": jaccard_top5,
            "shap_vs_native_spearman": sp_shap_native,
        },
        "top_grouped_original_features": grouped_combined[:top_k],
        "top_transformed_features": transformed_table[:top_k],
        "all_grouped_original_features": grouped_combined,
        "shap_matrix_sample": shap_mat,
        "X_sample": X_shap,
        "pdp_ice": pdp_data,
        "limitations": [
            "High importance scores reflect statistical model reliance, NOT clinical causation.",
            "Correlated cardiovascular features share attribution weight across correlated predictors.",
        ],
    }
