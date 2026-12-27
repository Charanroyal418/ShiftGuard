"""Research-only bounded counterfactual sensitivity exploration respecting constraints and OOD checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def generate_bounded_counterfactual(
    raw_record: dict[str, Any],
    raw_input_columns: list[str],
    continuous_columns: list[str],
    bundle: Any,
    calibrator: Any,
    ood_detector: Any,
    feature_bounds_df: pd.DataFrame,
    decision_threshold: float,
    immutable_columns: set[str],
    max_features_changed: int = 2,
    grid_steps: int = 9,
) -> dict[str, Any]:
    """Explore minimal model-sensitivity perturbations on mutable continuous features (NOT clinical advice)."""
    base_df = pd.DataFrame([raw_record])[raw_input_columns]
    X_base = np.asarray(bundle.preprocessor.transform(base_df), dtype=np.float32)
    base_raw_p = float(bundle.estimator.predict_proba(X_base)[:, 1][0])
    base_cal_p = float(calibrator.predict_positive_proba([base_raw_p])[0])
    base_class = int(base_cal_p >= decision_threshold)
    target_class = 1 - base_class

    mutable = [
        c
        for c in continuous_columns
        if c in raw_input_columns
        and c not in immutable_columns
        and c in feature_bounds_df.columns
        and pd.notna(base_df.iloc[0][c])
    ]
    if not mutable:
        return {
            "status": "deferred_no_mutable_continuous_features",
            "reason": "No mutable continuous input features available under clinical constraints.",
            "research_sensitivity_only": True,
        }

    # Precompute 5th-95th plausible training quantile bounds
    bounds: dict[str, tuple[float, float]] = {}
    for c in mutable:
        vals = pd.to_numeric(feature_bounds_df[c], errors="coerce").dropna()
        if len(vals) >= 10:
            q05, q95 = float(vals.quantile(0.05)), float(vals.quantile(0.95))
            if q95 > q05:
                bounds[c] = (q05, q95)

    best_cf: dict[str, Any] | None = None
    best_dist = float("inf")

    # 1-feature search across documented plausible bounds
    for col, (lo, hi) in bounds.items():
        orig_val = float(base_df.iloc[0][col])
        sd = max((hi - lo) / 4.0, 1e-6)
        grid = np.linspace(lo, hi, grid_steps)
        cand_rows = []
        for g_val in grid:
            row = base_df.iloc[0].copy()
            row[col] = float(g_val)
            cand_rows.append(row)
        cand_df = pd.DataFrame(cand_rows)[raw_input_columns]
        X_c = np.asarray(bundle.preprocessor.transform(cand_df), dtype=np.float32)
        c_probs = calibrator.predict_positive_proba(bundle.estimator.predict_proba(X_c)[:, 1])
        c_maha = ood_detector.score_mahalanobis(X_c)

        for idx, g_val in enumerate(grid):
            cls_c = int(c_probs[idx] >= decision_threshold)
            if cls_c == target_class:
                norm_d = abs(float(g_val) - orig_val) / sd
                if norm_d < best_dist:
                    best_dist = norm_d
                    best_cf = {
                        "status": "found_single_feature_sensitivity_flip",
                        "verified_flip": True,
                        "original_class": base_class,
                        "counterfactual_class": cls_c,
                        "original_calibrated_prob": round(base_cal_p, 6),
                        "counterfactual_calibrated_prob": round(float(c_probs[idx]), 6),
                        "changes": [
                            {
                                "feature": col,
                                "original_value": round(orig_val, 4),
                                "perturbed_value": round(float(g_val), 4),
                                "plausible_bound_5_95": [round(lo, 4), round(hi, 4)],
                            }
                        ],
                        "counterfactual_ood_mahalanobis": round(float(c_maha[idx]), 4),
                        "within_ood_threshold": bool(float(c_maha[idx]) <= float(ood_detector.mahalanobis_threshold)),
                        "research_sensitivity_only": True,
                        "disclaimer": "Explores mathematical model boundary only; NOT medical treatment or lifestyle advice.",
                    }

    if best_cf is not None or max_features_changed < 2 or len(bounds) < 2:
        if best_cf is not None:
            return best_cf
        return {
            "status": "no_flip_found_within_plausible_bounds",
            "verified_flip": False,
            "original_class": base_class,
            "original_calibrated_prob": round(base_cal_p, 6),
            "research_sensitivity_only": True,
            "limitations": "1-feature bounded perturbation within training 5th-95th quantiles did not flip the frozen model class.",
        }

    # Lightweight 2-feature boundary exploration across top 5 highest-variance mutable continuous features
    top_cols = sorted(bounds.keys(), key=lambda k: bounds[k][1] - bounds[k][0], reverse=True)[:5]
    for i in range(len(top_cols)):
        for j in range(i + 1, len(top_cols)):
            c1, c2 = top_cols[i], top_cols[j]
            lo1, hi1 = bounds[c1]
            lo2, hi2 = bounds[c2]
            o1, o2 = float(base_df.iloc[0][c1]), float(base_df.iloc[0][c2])
            sd1, sd2 = max((hi1 - lo1) / 4.0, 1e-6), max((hi2 - lo2) / 4.0, 1e-6)
            g1 = [lo1, 0.5 * (lo1 + o1), o1, 0.5 * (o1 + hi1), hi1]
            g2 = [lo2, 0.5 * (lo2 + o2), o2, 0.5 * (o2 + hi2), hi2]
            pairs = [(v1, v2) for v1 in g1 for v2 in g2]
            cand_rows = []
            for v1, v2 in pairs:
                r = base_df.iloc[0].copy()
                r[c1], r[c2] = float(v1), float(v2)
                cand_rows.append(r)
            cand_df = pd.DataFrame(cand_rows)[raw_input_columns]
            X_c = np.asarray(bundle.preprocessor.transform(cand_df), dtype=np.float32)
            c_probs = calibrator.predict_positive_proba(bundle.estimator.predict_proba(X_c)[:, 1])
            c_maha = ood_detector.score_mahalanobis(X_c)
            for idx, (v1, v2) in enumerate(pairs):
                cls_c = int(c_probs[idx] >= decision_threshold)
                if cls_c == target_class:
                    nd = abs(v1 - o1) / sd1 + abs(v2 - o2) / sd2
                    if nd < best_dist:
                        best_dist = nd
                        best_cf = {
                            "status": "found_two_feature_sensitivity_flip",
                            "verified_flip": True,
                            "original_class": base_class,
                            "counterfactual_class": cls_c,
                            "original_calibrated_prob": round(base_cal_p, 6),
                            "counterfactual_calibrated_prob": round(float(c_probs[idx]), 6),
                            "changes": [
                                {"feature": c1, "original_value": round(o1, 4), "perturbed_value": round(v1, 4), "plausible_bound_5_95": [round(lo1, 4), round(hi1, 4)]},
                                {"feature": c2, "original_value": round(o2, 4), "perturbed_value": round(v2, 4), "plausible_bound_5_95": [round(lo2, 4), round(hi2, 4)]},
                            ],
                            "counterfactual_ood_mahalanobis": round(float(c_maha[idx]), 4),
                            "within_ood_threshold": bool(float(c_maha[idx]) <= float(ood_detector.mahalanobis_threshold)),
                            "research_sensitivity_only": True,
                            "disclaimer": "Explores mathematical model boundary only; NOT medical treatment or lifestyle advice.",
                        }

    if best_cf is not None:
        return best_cf
    return {
        "status": "no_flip_found_within_plausible_bounds",
        "verified_flip": False,
        "original_class": base_class,
        "original_calibrated_prob": round(base_cal_p, 6),
        "research_sensitivity_only": True,
        "limitations": "Bounded 1- and 2-feature perturbations within 5th-95th training quantiles did not flip prediction.",
    }
