"""Phase 5 inductive split conformal prediction baseline using validation calibration split."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class BinarySplitConformalCalibrator:
    """Split conformal predictor using nonconformity score s(x, y) = 1 - P(Y=y|x)."""

    alpha: float
    qhat: float
    n_calibration: int

    def predict_sets(self, calibrated_pos_probs: np.ndarray) -> dict[str, Any]:
        p1 = np.clip(np.asarray(calibrated_pos_probs, dtype=float), 0.0, 1.0)
        p0 = 1.0 - p1
        s0 = 1.0 - p0  # = p1
        s1 = 1.0 - p1  # = p0
        include_0 = s0 <= self.qhat
        include_1 = s1 <= self.qhat

        sets: list[list[int]] = []
        for i in range(len(p1)):
            cset = []
            if include_0[i]:
                cset.append(0)
            if include_1[i]:
                cset.append(1)
            sets.append(cset)
        sizes = np.array([len(s) for s in sets], dtype=int)
        return {
            "prediction_sets": sets,
            "set_sizes": sizes,
            "singleton_mask": sizes == 1,
            "ambiguous_mask": sizes == 2,
            "empty_mask": sizes == 0,
        }


def fit_binary_conformal(
    y_cal: np.ndarray,
    cal_pos_probs: np.ndarray,
    alpha: float = 0.10,
    min_samples: int = 30,
) -> BinarySplitConformalCalibrator | None:
    """Fit conformal quantile solely on dedicated validation/calibration labels."""
    yc = np.asarray(y_cal, dtype=int)
    n = len(yc)
    if n < min_samples:
        return None
    p1 = np.clip(np.asarray(cal_pos_probs, dtype=float), 0.0, 1.0)
    p_true = np.where(yc == 1, p1, 1.0 - p1)
    nonconformity = 1.0 - p_true

    # Standard finite-sample split conformal quantile
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    qhat = float(np.quantile(nonconformity, q_level, method="higher"))
    return BinarySplitConformalCalibrator(alpha=alpha, qhat=round(qhat, 6), n_calibration=n)


def evaluate_conformal_sets(
    conformal: BinarySplitConformalCalibrator,
    y_eval: np.ndarray,
    eval_pos_probs: np.ndarray,
    accepted_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate empirical marginal, class-conditional, and selective-abstention conformal metrics."""
    ye = np.asarray(y_eval, dtype=int)
    out = conformal.predict_sets(eval_pos_probs)
    sets = out["prediction_sets"]
    sizes = out["set_sizes"]
    covered = np.array([int(ye[i]) in sets[i] for i in range(len(ye))], dtype=bool)

    cov_pos = float(covered[ye == 1].mean()) if (ye == 1).any() else None
    cov_neg = float(covered[ye == 0].mean()) if (ye == 0).any() else None
    interaction: dict[str, Any] | None = None
    if accepted_mask is not None:
        acc = np.asarray(accepted_mask, dtype=bool)
        abst = ~acc
        interaction = {
            "accepted_count": int(acc.sum()),
            "accepted_coverage": round(float(covered[acc].mean()), 4) if acc.any() else None,
            "accepted_avg_set_size": round(float(sizes[acc].mean()), 4) if acc.any() else None,
            "accepted_singleton_rate": round(float(out["singleton_mask"][acc].mean()), 4) if acc.any() else None,
            "abstained_count": int(abst.sum()),
            "abstained_coverage": round(float(covered[abst].mean()), 4) if abst.any() else None,
            "abstained_ambiguous_two_class_rate": round(float(out["ambiguous_mask"][abst].mean()), 4) if abst.any() else None,
        }

    return {
        "n_samples": int(len(ye)),
        "n_calibration": int(conformal.n_calibration),
        "target_coverage": round(1.0 - conformal.alpha, 4),
        "empirical_coverage": round(float(covered.mean()), 4),
        "coverage_class_0": round(cov_neg, 4) if cov_neg is not None else None,
        "coverage_class_1": round(cov_pos, 4) if cov_pos is not None else None,
        "class_coverage_gap": round(abs(cov_pos - cov_neg), 4) if (cov_pos is not None and cov_neg is not None) else None,
        "avg_set_size": round(float(sizes.mean()), 4),
        "singleton_rate": round(float(out["singleton_mask"].mean()), 4),
        "ambiguous_two_class_rate": round(float(out["ambiguous_mask"].mean()), 4),
        "empty_set_rate": round(float(out["empty_mask"].mean()), 4),
        "qhat": conformal.qhat,
        "abstention_interaction": interaction,
        "exchangeability_assumption_note": "Coverage guarantees assume exchangeability with the calibration split and can break under hospital/population distribution shift.",
    }
