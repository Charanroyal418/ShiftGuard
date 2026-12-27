"""Unsupervised Saerens-Latinne-Decaestecker (2002) EM prior-shift adaptation for external transfer."""

from __future__ import annotations

import numpy as np


def saerens_em_prior_adapt(
    proba_source: np.ndarray,
    source_prior_pos: float,
    max_iter: int = 80,
    tol: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """Adjust predicted probabilities strictly using UNLABELED target predictions (ZERO target labels).

    Returns (adapted_probabilities, estimated_target_positive_prior).
    """
    p_src = np.clip(np.asarray(proba_source, dtype=float), 1e-6, 1.0 - 1e-6)
    pi_src = float(np.clip(source_prior_pos, 1e-4, 1.0 - 1e-4))
    pi_tgt = pi_src

    for _ in range(max_iter):
        w_pos = (pi_tgt / pi_src) * p_src
        w_neg = ((1.0 - pi_tgt) / (1.0 - pi_src)) * (1.0 - p_src)
        denom = np.maximum(w_pos + w_neg, 1e-12)
        post = w_pos / denom
        new_pi = float(np.clip(np.mean(post), 1e-4, 1.0 - 1e-4))
        if abs(new_pi - pi_tgt) < tol:
            pi_tgt = new_pi
            p_out = post
            break
        pi_tgt = new_pi
    else:
        w_pos = (pi_tgt / pi_src) * p_src
        w_neg = ((1.0 - pi_tgt) / (1.0 - pi_src)) * (1.0 - p_src)
        p_out = w_pos / np.maximum(w_pos + w_neg, 1e-12)

    return np.clip(p_out, 1e-6, 1.0 - 1e-6), round(pi_tgt, 6)
