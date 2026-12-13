import json
import os
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from pipeline import make_preprocessor


def original_feature(col):
    """Map preprocessed column name back to original feature ('num__age' -> 'age')."""
    name = col.split("__", 1)[1]
    return name.rsplit("_", 1)[0] if col.startswith("cat__") else name


def load_llm_weights(json_path="data/raw/llm_ratings.json", features=None, floor=0.05):
    """Load LLM clinical relevance ratings from JSON and normalize to mean weight 1.0."""
    if not os.path.exists(json_path):
        alt = os.path.join(os.path.dirname(__file__), "..", json_path)
        if os.path.exists(alt):
            json_path = alt
    with open(json_path, encoding="utf-8") as f:
        payload = json.load(f)
    ratings = payload["ratings"] if "ratings" in payload else payload
    keys = list(features) if features is not None else list(ratings.keys())
    missing = [c for c in keys if c not in ratings]
    if missing:
        raise ValueError(f"Missing features in {json_path}: {missing}")
    vals = np.array([max(float(ratings[c]), 0.0) for c in keys])
    mean = vals.mean() if vals.mean() > 0 else 1.0
    w_llm = {c: max(v / mean, floor) for c, v in zip(keys, vals)}
    w_soft = {c: 0.5 + 0.5 * w_llm[c] for c in keys}
    return ratings, w_llm, w_soft


class FeatureWeighter(BaseEstimator, TransformerMixin):
    """Scales each column by sqrt(weight of its original feature).

    In an RBF kernel, scaling x_j by sqrt(w_j) yields
    K(x, z) = exp(-gamma * sum_j w_j * (x_j - z_j)^2),
    which guarantees positive semidefiniteness for all w_j >= 0.
    mode: 'uniform', 'mi', 'rf', or 'fixed' (pass a dict in `fixed`).
    """

    def __init__(self, mode="uniform", fixed=None, seed=42):
        self.mode = mode
        self.fixed = fixed
        self.seed = seed

    def fit(self, X, y=None):
        cols = list(X.columns)
        feats = [original_feature(c) for c in cols]
        names = sorted(set(feats))

        if self.mode == "uniform":
            col_score = np.ones(len(cols))
        elif self.mode == "mi":
            col_score = mutual_info_classif(X.values, y, random_state=self.seed)
        elif self.mode == "rf":
            rf = RandomForestClassifier(n_estimators=300, random_state=self.seed)
            col_score = rf.fit(X.values, y).feature_importances_
        elif self.mode == "fixed":
            col_score = None
        else:
            raise ValueError(f"unknown mode {self.mode}")

        if self.mode == "fixed":
            score = {f: max(float(self.fixed.get(f, 1.0)), 0.0) for f in names}
        elif self.mode == "uniform":
            score = {f: 1.0 for f in names}
        else:
            # Average per-column scores for multi-category one-hot features so
            # categoricals with many levels do not get inflated just by column count.
            score = {f: 0.0 for f in names}
            counts = {f: 0 for f in names}
            for f, s in zip(feats, col_score):
                score[f] += s
                counts[f] += 1
            score = {f: score[f] / max(counts[f], 1) for f in names}

        mean = np.mean(list(score.values())) or 1.0
        w = {f: max(score[f] / mean, 0.05) for f in names}  # mean weight = 1
        self.weights_ = w
        self.scale_ = np.sqrt(np.array([w[f] for f in feats]))
        return self

    def transform(self, X):
        return X.values * self.scale_


def make_weighted_svm(mode="uniform", fixed=None, seed=42, probability=False):
    """Build a leak-free weighted RBF-SVM pipeline."""
    return Pipeline([
        ("prep", make_preprocessor().set_output(transform="pandas")),
        ("weights", FeatureWeighter(mode=mode, fixed=fixed, seed=seed)),
        ("model", SVC(kernel="rbf", gamma="scale", probability=probability, random_state=seed)),
    ])
