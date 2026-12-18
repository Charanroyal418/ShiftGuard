import io
import json
import os
import sys
import threading
import time
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from audit import audit_uci_dataset, compute_distribution_shift_stats
from cardiac_modules import CARDIAC_MODALITIES, assess_acute_symptoms
from kernel_svm import load_llm_weights, make_weighted_svm
from load_data import load_all
from metrics import expected_calibration_error
from pipeline import CATEGORICAL, FEATURES, NUMERIC, make_gb, make_logreg, make_mlp, make_rf, make_svm
from rag import HAS_FAISS, Index, generate_explanation, load_docs, patient_query, summarize_patient_signals
from storage import ShiftGuardStorage

FEATURE_META = {
    "age": {"label": "Age", "unit": "years", "type": "float", "min": 18, "max": 105, "group": "Personal Information", "desc": "Patient age in years"},
    "sex": {"label": "Biological Sex", "unit": "0/1", "type": "categorical", "min": 0, "max": 1, "group": "Personal Information", "desc": "1 = Male, 0 = Female"},
    "trestbps": {"label": "Resting Blood Pressure", "unit": "mmHg", "type": "float", "min": 60, "max": 260, "group": "Vital Signs", "desc": "Resting systolic blood pressure at admission"},
    "thalach": {"label": "Max Heart Rate", "unit": "bpm", "type": "float", "min": 50, "max": 240, "group": "Vital Signs", "desc": "Maximum heart rate achieved during exercise"},
    "chol": {"label": "Serum Cholesterol", "unit": "mg/dL", "type": "float", "min": 70, "max": 700, "group": "Blood Investigations", "desc": "Total serum cholesterol"},
    "fbs": {"label": "Fasting Blood Sugar > 120", "unit": "0/1", "type": "categorical", "min": 0, "max": 1, "group": "Blood Investigations", "desc": "1 = >120 mg/dL, 0 = <=120 mg/dL"},
    "cp": {"label": "Chest Pain Type", "unit": "1-4", "type": "categorical", "min": 1, "max": 4, "group": "Medical History & Symptoms", "desc": "1 Typical angina, 2 Atypical, 3 Non-anginal, 4 Asymptomatic"},
    "exang": {"label": "Exercise-Induced Angina", "unit": "0/1", "type": "categorical", "min": 0, "max": 1, "group": "Cardiac Investigation Results", "desc": "1 = Yes, 0 = No"},
    "restecg": {"label": "Resting ECG", "unit": "0-2", "type": "categorical", "min": 0, "max": 2, "group": "Cardiac Investigation Results", "desc": "0 Normal, 1 ST-T wave abnormality, 2 LV hypertrophy"},
    "oldpeak": {"label": "ST Depression (Oldpeak)", "unit": "mm", "type": "float", "min": -3, "max": 8, "group": "Cardiac Investigation Results", "desc": "Exercise-induced ST depression relative to rest"},
    "slope": {"label": "Peak Exercise ST Slope", "unit": "1-3", "type": "categorical", "min": 1, "max": 3, "group": "Cardiac Investigation Results", "desc": "1 Upsloping, 2 Flat, 3 Downsloping"},
    "ca": {"label": "Major Vessels (Fluoroscopy)", "unit": "0-3", "type": "float", "min": 0, "max": 3, "group": "Cardiac Investigation Results", "desc": "Major vessels colored by fluoroscopy"},
    "thal": {"label": "Thallium Stress Result", "unit": "3/6/7", "type": "categorical", "min": 3, "max": 7, "group": "Cardiac Investigation Results", "desc": "3 Normal, 6 Fixed defect, 7 Reversible defect"},
}

MODEL_CATALOG = {
    "WeightedSVM_LLM": {
        "name": "WeightedSVM_LLM",
        "version": "1.2.0",
        "family": "Custom Weighted RBF Kernel SVM",
        "calibrated": True,
        "calibration_method": "Platt sigmoid scaling (5-fold internal CV)",
        "config": "kernel='rbf', gamma='scale', probability=True, LLM clinical priors (mean=1.0)",
    },
    "LogReg": {
        "name": "LogReg",
        "version": "1.0.0",
        "family": "L2 Logistic Regression",
        "calibrated": True,
        "calibration_method": "Native logistic log-odds probability",
        "config": "max_iter=1000, StandardScaler + OneHotEncoder",
    },
    "RandomForest": {
        "name": "RandomForest",
        "version": "1.0.0",
        "family": "Random Forest Ensemble",
        "calibrated": False,
        "calibration_method": "Uncalibrated ensemble vote fraction (raw score only)",
        "config": "n_estimators=300, median/mode imputation",
    },
    "SVM": {
        "name": "SVM",
        "version": "1.0.0",
        "family": "Uniform RBF Kernel SVM",
        "calibrated": True,
        "calibration_method": "Platt sigmoid scaling (5-fold internal CV)",
        "config": "kernel='rbf', gamma='scale', probability=True",
    },
    "GradBoost": {
        "name": "GradBoost",
        "version": "1.0.0",
        "family": "Histogram Gradient Boosting",
        "calibrated": False,
        "calibration_method": "Empirical tree boosting score (check ECE before thresholding)",
        "config": "max_iter=120, max_depth=4, learning_rate=0.06",
    },
    "NeuralNet": {
        "name": "NeuralNet",
        "version": "1.0.0",
        "family": "Compact Multi-Layer Perceptron",
        "calibrated": False,
        "calibration_method": "Uncalibrated sigmoid output (high cross-site ECE)",
        "config": "hidden_layer_sizes=(16, 8), early_stopping=True",
    },
}


def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class ShiftGuardBackend:
    """Thread-safe service layer for ShiftGuard ML, Shapley, LIME-surrogate, robustness jobs, datasets, cardiac safety, and RAG."""

    def __init__(self, db_path: str | None = None, models_dir: str | None = None):
        self._lock = threading.Lock()
        self.models_dir = models_dir or os.path.join(ROOT, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.storage = ShiftGuardStorage(db_path or os.path.join(ROOT, "data", "shiftguard.db"))

        self.init_error = None
        try:
            self.data = load_all(os.path.join(ROOT, "data", "raw"))
        except Exception as exc:
            self.data = pd.DataFrame(columns=FEATURES + ["site", "target", "num"])
            self.init_error = f"Failed to load UCI raw datasets: {exc}"

        try:
            self.ratings, self.w_llm, self.w_soft = load_llm_weights(
                os.path.join(ROOT, "data", "raw", "llm_ratings.json"), FEATURES
            )
            with open(os.path.join(ROOT, "data", "raw", "llm_ratings.json"), encoding="utf-8") as f:
                self.llm_payload = json.load(f)
        except Exception as exc:
            self.ratings = {f: 1.0 for f in FEATURES}
            self.w_llm = {f: 1.0 for f in FEATURES}
            self.w_soft = {f: 1.0 for f in FEATURES}
            self.llm_payload = {"ratings": self.ratings, "error": str(exc)}

        try:
            self.docs = load_docs(os.path.join(ROOT, "data", "docs"))
        except Exception:
            self.docs = {}

        self._rag_cache = {}
        self._model_cache = {}
        self._model_meta = {
            k: {
                "status": "persisted" if os.path.exists(self._artifact_path(k)) else "ready",
                "last_trained": None,
                "train_rows": None,
                "fit_ms": None,
                "artifact_saved": os.path.exists(self._artifact_path(k)),
                "best_params": None,
            }
            for k in MODEL_CATALOG
        }
        self._eval_cache = None

        self.prediction_history = self.storage.load_predictions(25)
        persisted_jobs = self.storage.load_experiments(30)
        self.robustness_jobs = {j["job_id"]: j for j in persisted_jobs}
        self.robustness_order = [j["job_id"] for j in persisted_jobs]
        self.rag_history = []
        self.uploaded_datasets = {}

        self.dataset_logs = (
            [f"[{_now_iso()}] ERROR loading UCI cohort: {self.init_error}"]
            if self.init_error
            else [
                f"[{_now_iso()}] Loaded UCI 4-site cohort (cleveland=270, hungarian=294, switzerland=123, va=200; total={len(self.data)}).",
                f"[{_now_iso()}] Replaced impossible zeros in chol and trestbps with NaN.",
            ]
        )

        saved_activity = self.storage.load_activity(40)
        self.activity_log = saved_activity or [
            {
                "time": _now_iso(),
                "type": "error" if self.init_error else "system",
                "message": self.init_error or f"ShiftGuard initialized with {len(self.data)} UCI records and {len(self.docs)} reference docs.",
            }
        ]

        saved_settings = self.storage.load_settings()
        default_settings = {
            "active_model": None if self.init_error else "WeightedSVM_LLM",
            "active_dataset": None if self.init_error else "uci_all",
            "train_scope": "all",
            "threshold": 0.70,
            "rag_backend": "tfidf",
            "rag_top_k": 3,
        }
        if saved_settings:
            default_settings.update(saved_settings)
        if self.init_error:
            default_settings["active_model"] = None
            default_settings["active_dataset"] = None
        self.settings = default_settings

        self.ext_df = self._try_load_external()
        self._has_sbert = self._check_pkg("sentence_transformers")
        self._has_shap_pkg = self._check_pkg("shap")
        self._has_xgboost = self._check_pkg("xgboost")
        self._has_lightgbm = self._check_pkg("lightgbm")
        self._has_fastapi = self._check_pkg("fastapi")

    def _artifact_path(self, model_name: str) -> str:
        return os.path.join(self.models_dir, f"{model_name}.joblib")

    def _meta_path(self, model_name: str) -> str:
        return os.path.join(self.models_dir, f"{model_name}.meta.json")

    def _check_pkg(self, name):
        try:
            __import__(name)
            return True
        except Exception:
            return False

    def _try_load_external(self):
        ext_path = os.path.join(ROOT, "data", "external", "z_alizadeh_sani.xlsx")
        if not os.path.exists(ext_path):
            return None
        try:
            df = pd.read_excel(ext_path, sheet_name=0)
            self.dataset_logs.append(f"[{_now_iso()}] Indexed external Z-Alizadeh Sani CAD file ({len(df)} records).")
            return df
        except Exception as exc:
            self.dataset_logs.append(f"[{_now_iso()}] External Excel load warning: {exc}")
            return None

    def _log_activity(self, kind, message):
        ts = _now_iso()
        with self._lock:
            self.activity_log.insert(0, {"time": ts, "type": kind, "message": message})
            self.activity_log = self.activity_log[:40]
        self.storage.append_activity(ts, kind, message)

    def _model_factory(self, model_name):
        factories = {
            "WeightedSVM_LLM": lambda: make_weighted_svm("fixed", fixed=self.w_llm, probability=True),
            "LogReg": make_logreg,
            "RandomForest": make_rf,
            "SVM": make_svm,
            "GradBoost": make_gb,
            "NeuralNet": make_mlp,
        }
        if model_name not in factories:
            raise ValueError(f"Unknown model: {model_name}")
        return factories[model_name]()

    def _save_model_artifact(self, model_name: str, clf, meta: dict):
        joblib.dump({"pipeline": clf, "features": FEATURES, "version": MODEL_CATALOG[model_name]["version"]}, self._artifact_path(model_name))
        with open(self._meta_path(model_name), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def get_fitted_model(self, model_name, train_scope="all", force=False, persist=False):
        if len(self.data) == 0:
            raise ValueError("No training dataset is loaded.")
        key = (model_name, train_scope)
        with self._lock:
            if not force and key in self._model_cache:
                return self._model_cache[key]

        t0 = time.perf_counter()
        train_df = self.data if train_scope == "all" else self.data[self.data["site"] != train_scope]

        clf = None
        loaded_from_disk = False
        if not force and train_scope == "all" and os.path.exists(self._artifact_path(model_name)):
            try:
                saved = joblib.load(self._artifact_path(model_name))
                if saved.get("features") == FEATURES:
                    clf = saved["pipeline"]
                    loaded_from_disk = True
            except Exception:
                clf = None

        if clf is None:
            clf = self._model_factory(model_name)
            clf.fit(train_df[FEATURES], train_df["target"])

        fit_ms = round((time.perf_counter() - t0) * 1000, 1)
        prep = clf.named_steps["prep"]
        X_tr = prep.transform(train_df[FEATURES])
        nn = NearestNeighbors(n_neighbors=5).fit(X_tr)

        baseline = {}
        for col in NUMERIC:
            baseline[col] = float(train_df[col].median())
        for col in CATEGORICAL:
            mode = train_df[col].mode(dropna=True)
            baseline[col] = float(mode.iloc[0]) if len(mode) else 0.0

        meta = {
            "status": "loaded_from_disk" if loaded_from_disk else "fitted",
            "last_trained": _now_iso(),
            "train_rows": int(len(train_df)),
            "train_scope": train_scope,
            "fit_ms": fit_ms,
            "artifact_saved": os.path.exists(self._artifact_path(model_name)),
            "best_params": self._model_meta.get(model_name, {}).get("best_params"),
        }
        if persist and train_scope == "all":
            self._save_model_artifact(model_name, clf, meta)
            meta["artifact_saved"] = True

        bundle = {
            "clf": clf,
            "nn": nn,
            "train_rows": int(len(train_df)),
            "baseline": baseline,
        }
        with self._lock:
            self._model_cache[key] = bundle
            self._model_meta[model_name] = meta
        return bundle

    def train_model_action(self, payload):
        model_name = payload.get("model") or self.settings["active_model"]
        if not model_name:
            raise ValueError("No model specified.")
        train_scope = payload.get("train_scope") or self.settings["train_scope"]
        persist = bool(payload.get("persist", True))
        bundle = self.get_fitted_model(model_name, train_scope, force=True, persist=persist)
        self._log_activity(
            "model",
            f"Fitted & persisted {model_name} (scope={train_scope}, n={bundle['train_rows']}) in {self._model_meta[model_name]['fit_ms']} ms.",
        )
        return {"model": model_name, "meta": self._model_meta[model_name]}

    def tune_model_action(self, payload):
        """Run leak-free Stratified 5-Fold GridSearchCV on training data only."""
        model_name = payload.get("model") or "WeightedSVM_LLM"
        train_scope = payload.get("train_scope") or "all"
        train_df = self.data if train_scope == "all" else self.data[self.data["site"] != train_scope]
        X, y = train_df[FEATURES], train_df["target"]

        grids = {
            "LogReg": {"model__C": [0.1, 0.5, 1.0, 2.0, 5.0]},
            "SVM": {"model__C": [0.5, 1.0, 2.0, 5.0], "model__gamma": ["scale", 0.05, 0.1]},
            "WeightedSVM_LLM": {"model__C": [0.5, 1.0, 2.0, 5.0], "model__gamma": ["scale", 0.05, 0.1]},
            "RandomForest": {"model__n_estimators": [150, 300], "model__max_depth": [None, 6, 10]},
            "GradBoost": {"model__max_depth": [3, 4, 5], "model__learning_rate": [0.03, 0.06, 0.1]},
            "NeuralNet": {"model__alpha": [0.0001, 0.005, 0.02]},
        }
        if model_name not in grids:
            raise ValueError(f"Unsupported model for tuning: {model_name}")

        t0 = time.perf_counter()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        gs = GridSearchCV(self._model_factory(model_name), grids[model_name], cv=cv, scoring="roc_auc", n_jobs=1)
        gs.fit(X, y)
        fit_ms = round((time.perf_counter() - t0) * 1000, 1)

        best_clf = gs.best_estimator_
        meta = {
            "status": "tuned",
            "last_trained": _now_iso(),
            "train_rows": int(len(train_df)),
            "train_scope": train_scope,
            "fit_ms": fit_ms,
            "cv_best_roc_auc": round(float(gs.best_score_), 4),
            "best_params": gs.best_params_,
            "artifact_saved": False,
        }
        if train_scope == "all":
            self._save_model_artifact(model_name, best_clf, meta)
            meta["artifact_saved"] = True

        prep = best_clf.named_steps["prep"]
        nn = NearestNeighbors(n_neighbors=5).fit(prep.transform(X))
        baseline = {col: float(train_df[col].median()) for col in NUMERIC}
        for col in CATEGORICAL:
            mode = train_df[col].mode(dropna=True)
            baseline[col] = float(mode.iloc[0]) if len(mode) else 0.0

        with self._lock:
            self._model_cache[(model_name, train_scope)] = {
                "clf": best_clf,
                "nn": nn,
                "train_rows": int(len(train_df)),
                "baseline": baseline,
            }
            self._model_meta[model_name] = meta

        self._log_activity("model", f"Tuned {model_name} via 5-fold GridSearchCV: best CV AUC={meta['cv_best_roc_auc']} ({gs.best_params_}).")
        return {"model": model_name, "meta": meta}

    def get_rag_index(self, backend="tfidf", size=200, overlap=40):
        key = (backend, size, overlap)
        with self._lock:
            if key in self._rag_cache:
                return self._rag_cache[key]
        idx = Index(
            backend=backend,
            size=size,
            overlap=overlap,
            folder=os.path.join(ROOT, "data", "docs"),
            use_faiss=True,
        )
        with self._lock:
            self._rag_cache[key] = idx
        return idx

    def _read_csv_safe(self, rel_path):
        full = os.path.join(ROOT, rel_path)
        if not os.path.exists(full):
            return None
        df = pd.read_csv(full)
        return json.loads(df.to_json(orient="records"))

    def _file_status(self, rel_path):
        full = os.path.join(ROOT, rel_path)
        if not os.path.exists(full):
            return {"exists": False, "mtime": None}
        ts = datetime.fromtimestamp(os.path.getmtime(full), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        return {"exists": True, "mtime": ts}

    def _compute_shapley(self, clf, baseline, row_dict, n_perms=40):
        """Monte Carlo Shapley values + local linear surrogate (LIME-style) sensitivity."""
        rng = np.random.default_rng(42)
        base_vals = [baseline[f] for f in FEATURES]
        patient_vals = [row_dict.get(f, np.nan) for f in FEATURES]

        rows = [list(base_vals)]
        meta = []
        for _ in range(n_perms):
            perm = rng.permutation(len(FEATURES))
            cur = list(base_vals)
            for idx in perm:
                cur[idx] = patient_vals[idx]
                rows.append(list(cur))
                meta.append(int(idx))

        batch_df = pd.DataFrame(rows, columns=FEATURES)
        probs = clf.predict_proba(batch_df)[:, 1]
        base_prob = float(probs[0])

        contribs = np.zeros(len(FEATURES))
        pos = 1
        for _ in range(n_perms):
            prev_p = base_prob
            for _step in range(len(FEATURES)):
                f_idx = meta[pos - 1]
                cur_p = float(probs[pos])
                contribs[f_idx] += cur_p - prev_p
                prev_p = cur_p
                pos += 1
        contribs /= n_perms

        # Local binary-mask surrogate (LIME-style Ridge regression on feature presence)
        n_lime = 120
        masks = rng.integers(0, 2, size=(n_lime, len(FEATURES)))
        lime_rows = []
        for m in masks:
            lime_rows.append([patient_vals[j] if m[j] == 1 else base_vals[j] for j in range(len(FEATURES))])
        lime_probs = clf.predict_proba(pd.DataFrame(lime_rows, columns=FEATURES))[:, 1]
        dists = np.sqrt(((1 - masks) ** 2).sum(axis=1))
        weights = np.exp(-(dists ** 2) / (2 * (3.5 ** 2)))
        ridge = Ridge(alpha=1.0).fit(masks, lime_probs, sample_weight=weights)
        lime_coefs = ridge.coef_

        ranked = []
        for i, f in enumerate(FEATURES):
            val = row_dict.get(f, np.nan)
            ranked.append({
                "feature": f,
                "label": FEATURE_META[f]["label"],
                "unit": FEATURE_META[f]["unit"],
                "value": None if (val is None or pd.isna(val)) else round(float(val), 3),
                "baseline": round(float(baseline[f]), 3),
                "contribution": round(float(contribs[i]), 4),
                "abs_contribution": round(float(abs(contribs[i])), 4),
                "lime_effect": round(float(lime_coefs[i]), 4),
                "llm_weight": round(float(self.w_llm[f]), 3),
            })
        ranked.sort(key=lambda x: x["abs_contribution"], reverse=True)
        return base_prob, ranked

    def predict(self, payload):
        patient = payload.get("patient", {})
        model_name = payload.get("model") or self.settings.get("active_model")
        if not model_name:
            raise ValueError("No active model loaded. Select or load a model first.")
        train_scope = payload.get("train_scope") or self.settings["train_scope"]
        threshold = float(payload.get("threshold", self.settings["threshold"]))
        rag_backend = payload.get("rag_backend") or self.settings["rag_backend"]

        if not (0.5 <= threshold <= 0.99):
            raise ValueError("Abstention threshold must be between 0.50 and 0.99.")

        row_dict = {}
        missing_features = []
        for f in FEATURES:
            v = patient.get(f)
            if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
                row_dict[f] = np.nan
                missing_features.append(f)
            else:
                val = float(v)
                meta = FEATURE_META[f]
                if val < meta["min"] or val > meta["max"]:
                    raise ValueError(f"{meta['label']} ({f})={val} is outside valid bounds [{meta['min']}, {meta['max']}].")
                row_dict[f] = val

        if np.isnan(row_dict["age"]):
            raise ValueError("Age is required to run inference.")

        bundle = self.get_fitted_model(model_name, train_scope)
        clf = bundle["clf"]
        X_one = pd.DataFrame([row_dict])[FEATURES]
        p = float(clf.predict_proba(X_one)[0, 1])
        conf = max(p, 1.0 - p)
        entropy = float(-(p * np.log2(max(p, 1e-9)) + (1 - p) * np.log2(max(1 - p, 1e-9))))

        imputation_report = [
            {
                "feature": f,
                "label": FEATURE_META[f]["label"],
                "imputed_with": round(float(bundle["baseline"][f]), 3),
            }
            for f in missing_features
        ]

        ens_probs = {}
        for m_name in ["LogReg", "RandomForest", "SVM", "GradBoost", "WeightedSVM_LLM"]:
            b = self.get_fitted_model(m_name, train_scope)
            ens_probs[m_name] = float(b["clf"].predict_proba(X_one)[0, 1])
        disagreement = float(np.std(list(ens_probs.values())))

        X_one_prep = clf.named_steps["prep"].transform(X_one)
        nn_dist = float(bundle["nn"].kneighbors(X_one_prep)[0].mean())

        abstained = conf < threshold or len(missing_features) >= 6
        high_uncertainty = (not abstained) and (
            conf < min(threshold + 0.08, 0.85) or disagreement > 0.14 or len(missing_features) >= 3
        )
        status = "abstained" if abstained else ("high_uncertainty" if high_uncertainty else "generated")
        category = "Abstained — Refer for Review" if abstained else (
            "Elevated Risk Association" if p >= 0.5 else "Lower Risk Association"
        )

        base_prob, shap_ranked = self._compute_shapley(clf, bundle["baseline"], row_dict)

        q = patient_query(row_dict)
        hits = []
        rag_engine = "unavailable"
        rag_b_used = rag_backend
        if self.docs:
            try:
                idx = self.get_rag_index(backend=rag_backend)
            except Exception:
                idx = self.get_rag_index(backend="tfidf")
            hits = idx.search(q, k=int(self.settings["rag_top_k"]), min_score=0.05)
            rag_engine = idx.vector_engine
            rag_b_used = idx.backend

        explanation_text = generate_explanation(
            "elevated heart disease risk" if p >= 0.5 else "lower heart disease risk",
            conf,
            abstained,
            row_dict,
            hits,
            use_llm=False,
        )

        m_info = MODEL_CATALOG[model_name]
        result = {
            "id": f"pred-{len(self.prediction_history) + 1:03d}",
            "timestamp": _now_iso(),
            "model": model_name,
            "model_version": m_info["version"],
            "is_calibrated": m_info["calibrated"],
            "calibration_note": m_info["calibration_method"],
            "train_scope": train_scope,
            "train_rows": bundle["train_rows"],
            "status": status,
            "abstained": abstained,
            "high_uncertainty": high_uncertainty,
            "category": category,
            "probability": round(p, 4),
            "baseline_probability": round(base_prob, 4),
            "confidence": round(conf, 4),
            "entropy": round(entropy, 4),
            "disagreement": round(disagreement, 4),
            "nn_distance": round(nn_dist, 3),
            "threshold": threshold,
            "missing_count": len(missing_features),
            "missing_features": missing_features,
            "imputation_report": imputation_report,
            "ensemble_probs": {k: round(v, 4) for k, v in ens_probs.items()},
            "signals": summarize_patient_signals(row_dict),
            "shap_method": "Monte Carlo Shapley (40 perms) + LIME-style Ridge surrogate",
            "shap": shap_ranked,
            "rag_query": q,
            "rag_engine": rag_engine,
            "rag_backend": rag_b_used,
            "retrieved": hits,
            "explanation": explanation_text,
            "patient": {k: (None if pd.isna(v) else v) for k, v in row_dict.items()},
        }

        with self._lock:
            self.prediction_history.insert(0, result)
            self.prediction_history = self.prediction_history[:25]
        self.storage.save_prediction(result)
        self._log_activity(
            "prediction",
            f"{result['id']} via {model_name} (scope={train_scope}): {status}, conf={result['confidence']:.2f}, missing={len(missing_features)}.",
        )
        return result

    def _downsample_curve(self, x_arr, y_arr, max_pts=45):
        if len(x_arr) <= max_pts:
            return [[round(float(x), 4), round(float(y), 4)] for x, y in zip(x_arr, y_arr)]
        idx = np.linspace(0, len(x_arr) - 1, max_pts, dtype=int)
        return [[round(float(x_arr[i]), 4), round(float(y_arr[i]), 4)] for i in idx]

    def _summarize_preds(self, y, p):
        pred = (p >= 0.5).astype(int)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        fpr, tpr, _ = roc_curve(y, p)
        prec_c, rec_c, _ = precision_recall_curve(y, p)
        rep = classification_report(y, pred, output_dict=True, zero_division=0)

        edges = np.linspace(0, 1, 11)
        bin_ids = np.digitize(p, edges[1:-1])
        cal_bins = []
        for b in range(10):
            mask = bin_ids == b
            if mask.sum() > 0:
                cal_bins.append({
                    "bin": f"{edges[b]:.1f}-{edges[b+1]:.1f}",
                    "n": int(mask.sum()),
                    "pred_mean": round(float(p[mask].mean()), 3),
                    "obs_rate": round(float(y[mask].mean()), 3),
                })

        return {
            "n": int(len(y)),
            "accuracy": round(float(accuracy_score(y, pred)), 3),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 3),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 3),
            "specificity": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 3),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 3),
            "roc_auc": round(float(roc_auc_score(y, p)), 3),
            "pr_auc": round(float(average_precision_score(y, p)), 3),
            "brier": round(float(brier_score_loss(y, p)), 3),
            "ece": round(float(expected_calibration_error(y, p)), 3),
            "confusion_matrix": cm.tolist(),
            "roc_curve": self._downsample_curve(fpr, tpr),
            "pr_curve": self._downsample_curve(rec_c[::-1], prec_c[::-1]),
            "cal_bins": cal_bins,
            "report": {
                "class_0": {k: round(float(v), 3) if k != "support" else int(v) for k, v in rep["0"].items()},
                "class_1": {k: round(float(v), 3) if k != "support" else int(v) for k, v in rep["1"].items()},
                "macro_avg": {k: round(float(v), 3) if k != "support" else int(v) for k, v in rep["macro avg"].items()},
                "weighted_avg": {k: round(float(v), 3) if k != "support" else int(v) for k, v in rep["weighted avg"].items()},
            },
        }

    def get_model_evaluations(self):
        with self._lock:
            if self._eval_cache is not None:
                return self._eval_cache

        df = self.data
        models = list(MODEL_CATALOG.keys())
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        eval_out = {"pooled_cv": {}, "loso_cross_site": {}, "raw_preds": {}}

        for name in models:
            oof_y, oof_p = [], []
            for tr_idx, te_idx in skf.split(df, df["target"]):
                tr, te = df.iloc[tr_idx], df.iloc[te_idx]
                m = self._model_factory(name).fit(tr[FEATURES], tr["target"])
                oof_y.append(te["target"].values)
                oof_p.append(m.predict_proba(te[FEATURES])[:, 1])
            y_pool = np.concatenate(oof_y)
            p_pool = np.concatenate(oof_p)
            eval_out["pooled_cv"][name] = self._summarize_preds(y_pool, p_pool)

            loso_y, loso_p = [], []
            for site in df["site"].unique():
                tr, te = df[df["site"] != site], df[df["site"] == site]
                m = self._model_factory(name).fit(tr[FEATURES], tr["target"])
                loso_y.append(te["target"].values)
                loso_p.append(m.predict_proba(te[FEATURES])[:, 1])
            y_loso = np.concatenate(loso_y)
            p_loso = np.concatenate(loso_p)
            eval_out["loso_cross_site"][name] = self._summarize_preds(y_loso, p_loso)

            eval_out["raw_preds"][name] = {
                "pooled_cv": {"y": y_pool, "p": p_pool},
                "loso_cross_site": {"y": y_loso, "p": p_loso},
            }

        with self._lock:
            self._eval_cache = eval_out
        return eval_out

    def evaluate_uncertainty(self, payload):
        model = payload.get("model") or self.settings.get("active_model") or "WeightedSVM_LLM"
        regime = payload.get("regime") or "loso_cross_site"
        threshold = float(payload.get("threshold", self.settings["threshold"]))

        evals = self.get_model_evaluations()
        if model not in evals["raw_preds"]:
            raise ValueError(f"Unknown model: {model}")
        if regime not in ("loso_cross_site", "pooled_cv"):
            raise ValueError(f"Unknown regime: {regime}")

        raw = evals["raw_preds"][model][regime]
        y, p = raw["y"], raw["p"]
        conf = np.maximum(p, 1.0 - p)
        correct = ((p >= 0.5).astype(int) == y).astype(int)

        mask = conf >= threshold
        n = int(len(y))
        accepted = int(mask.sum())
        rejected = n - accepted
        full_acc = float(correct.mean())
        acc_kept = float(correct[mask].mean()) if accepted > 0 else None
        sel_risk = (1.0 - acc_kept) if acc_kept is not None else None
        brier_kept = float(brier_score_loss(y[mask], p[mask])) if accepted > 0 else None
        ece_kept = float(expected_calibration_error(y[mask], p[mask])) if accepted > 0 else None

        counts, edges = np.histogram(conf, bins=10, range=(0.5, 1.0))
        hist = {
            "bins": [f"{edges[i]:.2f}-{edges[i+1]:.2f}" for i in range(len(counts))],
            "counts": [int(c) for c in counts],
        }

        curve = []
        for t in np.round(np.linspace(0.50, 0.95, 10), 2):
            m = conf >= t
            cov = float(m.mean())
            acc = float(correct[m].mean()) if m.any() else None
            risk = (1.0 - acc) if acc is not None else None
            curve.append({
                "threshold": float(t),
                "coverage": round(cov, 3),
                "accepted": int(m.sum()),
                "accuracy": round(acc, 3) if acc is not None else None,
                "selective_risk": round(risk, 3) if risk is not None else None,
            })

        summary = evals[regime][model]
        return {
            "model": model,
            "regime": regime,
            "threshold": threshold,
            "is_calibrated": MODEL_CATALOG[model]["calibrated"],
            "calibration_method": MODEL_CATALOG[model]["calibration_method"],
            "n": n,
            "accepted": accepted,
            "rejected": rejected,
            "coverage": round(accepted / n, 3),
            "full_accuracy": round(full_acc, 3),
            "accepted_accuracy": round(acc_kept, 3) if acc_kept is not None else None,
            "accuracy_gain": round(acc_kept - full_acc, 3) if acc_kept is not None else None,
            "selective_risk": round(sel_risk, 3) if sel_risk is not None else None,
            "brier_full": summary["brier"],
            "ece_full": summary["ece"],
            "brier_accepted": round(brier_kept, 3) if brier_kept is not None else None,
            "ece_accepted": round(ece_kept, 3) if ece_kept is not None else None,
            "cal_bins": summary["cal_bins"],
            "histogram": hist,
            "risk_coverage_curve": curve,
        }

    def start_robustness_job(self, payload):
        model_name = payload.get("model") or self.settings.get("active_model") or "WeightedSVM_LLM"
        dataset_key = payload.get("dataset") or "va"
        eval_mode = payload.get("eval_mode") or "single_cohort"
        missing_pct = int(payload.get("missing_pct", 20))
        mechanism = payload.get("mechanism") or "MCAR"
        shift_type = payload.get("shift_type") or "missing_sim"
        noise_std = float(payload.get("noise_std", 0.5 if "noise" in shift_type else 0.0))

        job_id = f"EXP-{len(self.robustness_order) + 1:03d}"
        job = {
            "job_id": job_id,
            "created_at": _now_iso(),
            "model": model_name,
            "dataset": "all_4_sites (LOSO)" if eval_mode == "loso_all" else dataset_key,
            "dataset_key": dataset_key,
            "eval_mode": eval_mode,
            "missing_pct": missing_pct,
            "mechanism": mechanism,
            "shift_type": shift_type,
            "noise_std": noise_std,
            "status": "running",
            "progress": 5,
            "logs": [f"[{_now_iso()}] Queued {job_id}: mode={eval_mode}, model={model_name}, dataset={dataset_key}, mechanism={mechanism}, missing={missing_pct}%."],
            "result": None,
            "error": None,
        }
        with self._lock:
            self.robustness_jobs[job_id] = job
            self.robustness_order.insert(0, job_id)
        self.storage.save_experiment(job)
        self._log_activity("experiment", f"Started robustness job {job_id} ({eval_mode}, {model_name}).")

        t = threading.Thread(target=self._run_robustness_worker, args=(job_id,), daemon=True)
        t.start()
        return job

    def _apply_missing_mechanism(self, df, missing_pct, mechanism, rng):
        if missing_pct <= 0 and mechanism != "drop_ca_thal":
            return df
        out = df.copy()
        frac = missing_pct / 100.0
        if mechanism == "drop_ca_thal":
            out["ca"] = np.nan
            out["thal"] = np.nan
            return out
        if mechanism == "MAR":
            age_med = out["age"].median()
            prob = np.where(out["age"] >= age_med, min(frac * 1.45, 0.9), max(frac * 0.55, 0.0))
            for c in [f for f in FEATURES if f not in ("age", "sex")]:
                out.loc[rng.random(len(out)) < prob, c] = np.nan
            return out
        if mechanism == "MNAR":
            for c in FEATURES:
                if c in NUMERIC and out[c].notna().any():
                    med = out[c].median()
                    prob = np.where(out[c].fillna(med) > med, min(frac * 1.5, 0.9), max(frac * 0.5, 0.0))
                else:
                    prob = frac
                out.loc[rng.random(len(out)) < prob, c] = np.nan
            return out
        for c in FEATURES:
            out.loc[rng.random(len(out)) < frac, c] = np.nan
        return out

    def _run_robustness_worker(self, job_id):
        def log(msg, pct):
            with self._lock:
                self.robustness_jobs[job_id]["logs"].append(f"[{_now_iso()}] {msg}")
                self.robustness_jobs[job_id]["progress"] = pct

        try:
            job = self.robustness_jobs[job_id]
            model_name = job["model"]
            ds_key = job["dataset_key"]
            eval_mode = job["eval_mode"]
            missing_pct = job["missing_pct"]
            mechanism = job["mechanism"]
            shift_type = job["shift_type"]
            noise_std = job["noise_std"]

            num_std = self.data[NUMERIC].std()
            dataset_wise = []
            cohorts = ["cleveland", "hungarian", "switzerland", "va"] if eval_mode == "loso_all" else [ds_key]
            shift_ks_summary = []

            for idx_c, target_key in enumerate(cohorts):
                pct_base = 15 + int((idx_c / max(len(cohorts), 1)) * 70)
                log(f"Evaluating cohort '{target_key}' with {model_name}...", pct_base)
                if target_key in ("cleveland", "hungarian", "switzerland", "va"):
                    train_scope = target_key
                    train_ref = self.data[self.data["site"] != target_key]
                    test_df = self.data[self.data["site"] == target_key].copy()
                elif target_key == "external_z_alizadeh":
                    if self.ext_df is None:
                        raise ValueError("External Z-Alizadeh Sani dataset is not available.")
                    train_scope = "all"
                    train_ref = self.data
                    e = self.ext_df
                    out = pd.DataFrame()
                    out["age"] = e["Age"].astype(float)
                    out["sex"] = (e["Sex"].astype(str).str.strip().str.lower() == "male").astype(float)
                    out["trestbps"] = e["BP"].astype(float)
                    out["chol"] = e["LDL"] + e["HDL"] + e["TG"] / 5.0
                    out["fbs"] = (e["FBS"] > 120).astype(float)
                    cp = np.full(len(e), 4.0)
                    cp[(e["Nonanginal"] == "Y").values] = 3.0
                    cp[(e["Atypical"] == "Y").values] = 2.0
                    cp[(e["Typical Chest Pain"] == 1).values] = 1.0
                    out["cp"] = cp
                    for missing_f in ("restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"):
                        out[missing_f] = np.nan
                    out["target"] = (e["Cath"].astype(str).str.strip().str.lower() == "cad").astype(int)
                    test_df = out
                elif target_key in self.uploaded_datasets:
                    train_scope = "all"
                    train_ref = self.data
                    up = self.uploaded_datasets[target_key]["df"]
                    if "target" not in up.columns:
                        raise ValueError(f"Uploaded dataset '{target_key}' has no 'target' column.")
                    test_df = up.copy()
                else:
                    raise ValueError(f"Unsupported evaluation dataset: {target_key}")

                clf = self.get_fitted_model(model_name, train_scope)["clf"]
                y_clean = test_df["target"].astype(int).values
                p_clean = clf.predict_proba(test_df[FEATURES])[:, 1]
                clean_met = self._summarize_preds(y_clean, p_clean)

                reps = 1 if (missing_pct == 0 and noise_std == 0 and mechanism != "drop_ca_thal") else 3
                shift_runs = []
                last_corrupted = test_df
                for rep in range(reps):
                    rng = np.random.default_rng(900 + rep)
                    corrupted = test_df.copy()
                    if shift_type == "male_only":
                        corrupted = corrupted[corrupted["sex"] == 1]
                    elif shift_type == "female_only":
                        corrupted = corrupted[corrupted["sex"] == 0]
                    if noise_std > 0 and shift_type in ("gaussian_noise", "combined_shift"):
                        for c in NUMERIC:
                            corrupted[c] = corrupted[c] + rng.normal(0, noise_std * num_std[c], len(corrupted))
                    if shift_type in ("missing_sim", "combined_shift", "drop_ca_thal") or mechanism == "drop_ca_thal":
                        mech = "drop_ca_thal" if shift_type == "drop_ca_thal" else mechanism
                        corrupted = self._apply_missing_mechanism(corrupted, missing_pct, mech, rng)

                    y_sub = corrupted["target"].astype(int).values
                    if len(y_sub) < 10 or len(np.unique(y_sub)) < 2:
                        raise ValueError(f"Evaluation slice '{target_key}' has too few samples or one class.")
                    p_sh = clf.predict_proba(corrupted[FEATURES])[:, 1]
                    shift_runs.append(self._summarize_preds(y_sub, p_sh))
                    last_corrupted = corrupted

                if idx_c == 0:
                    shift_ks_summary = compute_distribution_shift_stats(train_ref, last_corrupted)

                shifted_avg = {
                    k: round(float(np.mean([m[k] for m in shift_runs])), 3)
                    for k in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "brier", "ece"]
                }
                dataset_wise.append({
                    "dataset": target_key,
                    "n": int(len(y_clean)),
                    "clean": {k: clean_met[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "brier", "ece"]},
                    "shifted": shifted_avg,
                })

            log("Aggregating cross-cohort metrics...", 95)
            agg_clean = {
                k: round(float(np.mean([d["clean"][k] for d in dataset_wise])), 3)
                for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "brier", "ece"]
            }
            agg_shifted = {
                k: round(float(np.mean([d["shifted"][k] for d in dataset_wise])), 3)
                for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "brier", "ece"]
            }
            result = {
                "n_eval": int(sum(d["n"] for d in dataset_wise)),
                "clean": agg_clean,
                "shifted": agg_shifted,
                "dataset_wise": dataset_wise,
                "ks_shift_stats": shift_ks_summary,
                "auc_delta": round(agg_shifted["roc_auc"] - agg_clean["roc_auc"], 3),
                "acc_delta": round(agg_shifted["accuracy"] - agg_clean["accuracy"], 3),
            }
            with self._lock:
                self.robustness_jobs[job_id]["status"] = "completed"
                self.robustness_jobs[job_id]["progress"] = 100
                self.robustness_jobs[job_id]["result"] = result
                self.robustness_jobs[job_id]["logs"].append(
                    f"[{_now_iso()}] Completed: clean AUC={agg_clean['roc_auc']}, shifted AUC={agg_shifted['roc_auc']} (delta {result['auc_delta']:+.3f})."
                )
            self.storage.save_experiment(self.robustness_jobs[job_id])
            self._log_activity("experiment", f"Completed {job_id}: shifted ROC-AUC={agg_shifted['roc_auc']} ({result['auc_delta']:+.3f}).")
        except Exception as exc:
            with self._lock:
                self.robustness_jobs[job_id]["status"] = "failed"
                self.robustness_jobs[job_id]["progress"] = 100
                self.robustness_jobs[job_id]["error"] = str(exc)
                self.robustness_jobs[job_id]["logs"].append(f"[{_now_iso()}] FAILED: {exc}")
            self.storage.save_experiment(self.robustness_jobs[job_id])
            self._log_activity("error", f"Robustness job {job_id} failed: {exc}")

    def get_robustness_jobs(self):
        with self._lock:
            return [self.robustness_jobs[jid] for jid in self.robustness_order]

    def upload_dataset(self, payload):
        filename = os.path.basename((payload.get("filename") or "uploaded.csv").strip())
        csv_text = payload.get("csv_text") or ""
        if not csv_text.strip():
            raise ValueError("Uploaded CSV file is empty.")
        df = pd.read_csv(io.StringIO(csv_text))
        missing_cols = [c for c in FEATURES if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Schema validation failed. Missing required ShiftGuard columns: {', '.join(missing_cols)}")

        logs = [f"[{_now_iso()}] Parsed '{filename}' ({len(df)} rows, {len(df.columns)} columns)."]
        for c in FEATURES:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if "target" in df.columns:
            df["target"] = pd.to_numeric(df["target"], errors="coerce")
            logs.append(f"[{_now_iso()}] Target column detected (positive rate={df['target'].mean():.2%}).")
        else:
            logs.append(f"[{_now_iso()}] No 'target' column found: preview/missingness ready, supervised evaluation disabled.")

        key = f"upload:{filename}"
        with self._lock:
            self.uploaded_datasets[key] = {"name": filename, "df": df, "logs": logs}
            self.dataset_logs = (logs + self.dataset_logs)[:40]
        self._log_activity("dataset", f"Uploaded and validated CSV '{filename}' ({len(df)} rows).")
        return self.inspect_dataset(key)

    def inspect_dataset(self, key="uci_all"):
        if key == "uci_all":
            df = self.data
            title = "UCI Multi-Hospital Cohort (Combined)"
            source = "UCI Machine Learning Repository (ID 45)"
        elif key in ("cleveland", "hungarian", "switzerland", "va"):
            df = self.data[self.data["site"] == key]
            title = f"UCI Cohort — {key.title()}"
            source = f"processed.{key}.data"
        elif key == "external_z_alizadeh":
            if self.ext_df is None:
                raise ValueError("External Z-Alizadeh Sani dataset not available.")
            df = self.ext_df
            title = "Z-Alizadeh Sani CAD Dataset (External)"
            source = "data/external/z_alizadeh_sani.xlsx"
        elif key in self.uploaded_datasets:
            up = self.uploaded_datasets[key]
            df = up["df"]
            title = f"Uploaded CSV — {up['name']}"
            source = "User Upload (Session)"
        else:
            raise ValueError(f"Unknown dataset key: {key}")

        schema_cols = []
        for col in df.columns:
            schema_cols.append({
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": int(df[col].isna().sum()),
                "missing_pct": round(float(df[col].isna().mean() * 100), 1),
                "in_features": col in FEATURES,
            })

        preview = json.loads(df.head(20).to_json(orient="records"))
        target_dist = None
        if "target" in df.columns and df["target"].notna().any():
            vc = df["target"].dropna().astype(int).value_counts().to_dict()
            target_dist = {"negative_0": int(vc.get(0, 0)), "positive_1": int(vc.get(1, 0))}
        elif "Cath" in df.columns:
            vc = (df["Cath"].astype(str).str.strip().str.lower() == "cad").astype(int).value_counts().to_dict()
            target_dist = {"negative_0": int(vc.get(0, 0)), "positive_1": int(vc.get(1, 0))}

        missing_required = [c for c in FEATURES if c not in df.columns]
        return {
            "key": key,
            "title": title,
            "source": source,
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "schema_valid": len(missing_required) == 0,
            "missing_required_cols": missing_required,
            "target_dist": target_dist,
            "schema": schema_cols,
            "preview": preview,
            "logs": self.dataset_logs[:15],
        }

    def rag_chat(self, payload):
        query = (payload.get("query") or "").strip()
        if not query:
            raise ValueError("Query cannot be empty.")
        if not self.docs:
            raise ValueError("No medical documents are indexed in data/docs.")
        backend = payload.get("backend") or self.settings["rag_backend"]
        top_k = int(payload.get("top_k") or self.settings["rag_top_k"])
        try:
            idx = self.get_rag_index(backend=backend)
        except Exception:
            idx = self.get_rag_index(backend="tfidf")

        min_score = 0.08 if idx.backend == "tfidf" else 0.25
        hits = idx.search(query, k=top_k, min_score=min_score)

        if not hits:
            answer = (
                "Insufficient supporting evidence found in the indexed local corpus (6 CDC/HHS/MedlinePlus documents) "
                f"above similarity threshold {min_score}. No passages or citations were fabricated.\n\n"
                "Topics covered locally include angina, cholesterol/lipids, blood pressure, diabetes risk, resting ECG overview, and cardiovascular prevention."
            )
        else:
            lines = []
            for h in hits:
                sent = h["text"].split(". ")[0].strip()
                if not sent.endswith("."):
                    sent += "."
                lines.append(f"[{h['id']}] {sent}")
            answer = (
                "Grounded evidence excerpts retrieved from the local medical corpus:\n\n"
                + "\n".join(f"• {l}" for l in lines)
                + "\n\nNote: Retrieved passages provide medical literature context only, do not alter the ML model, and are not a clinical diagnosis."
            )

        entry = {
            "time": _now_iso(),
            "query": query,
            "backend": idx.backend,
            "vector_engine": idx.vector_engine,
            "n_chunks": len(idx.chunks),
            "insufficient_evidence": len(hits) == 0,
            "answer": answer,
            "sources": hits,
        }
        with self._lock:
            self.rag_history.insert(0, entry)
            self.rag_history = self.rag_history[:20]
        self._log_activity("rag", f"RAG query via {idx.backend}/{idx.vector_engine}: '{query[:48]}'")
        return entry

    def get_bootstrap_payload(self):
        evals_json = {"pooled_cv": {}, "loso_cross_site": {}}
        eval_error = None
        if len(self.data) > 0:
            try:
                evals = self.get_model_evaluations()
                evals_json = {
                    "pooled_cv": evals["pooled_cv"],
                    "loso_cross_site": evals["loso_cross_site"],
                }
            except Exception as exc:
                eval_error = str(exc)

        artifact_files = {
            "step3_summary": self._file_status("results/step3_summary.csv"),
            "step4_calibration": self._file_status("results/step4_calibration_summary.csv"),
            "step7_summary": self._file_status("results/step7_summary.csv"),
            "step8_abstention": self._file_status("results/step8_abstention.csv"),
            "step9_shift_raw": self._file_status("results/step9_shift_raw.csv"),
            "step11_rag": self._file_status("results/step11_rag_sensitivity_real.csv"),
            "step12_external": self._file_status("results/step12_external.csv"),
        }

        pending_ops = []
        if self.init_error:
            pending_ops.append({"severity": "error", "item": self.init_error})
        if eval_error:
            pending_ops.append({"severity": "error", "item": f"Evaluation pipeline incomplete: {eval_error}"})
        if not self.settings.get("active_model"):
            pending_ops.append({"severity": "warn", "item": "No active model configured. Load or fit a model in Model Management."})
        if not self.settings.get("active_dataset"):
            pending_ops.append({"severity": "warn", "item": "No dataset selected. Choose or upload a dataset in Dataset Management."})
        if not self._has_shap_pkg:
            pending_ops.append({"severity": "info", "item": "`shap` package not installed; using built-in Monte Carlo Shapley + LIME-style Ridge surrogate."})
        if not self._has_xgboost:
            pending_ops.append({"severity": "info", "item": "`xgboost` not installed; using scikit-learn HistGradientBoostingClassifier (`GradBoost`)."})
        if not self._has_fastapi:
            pending_ops.append({"severity": "info", "item": "Running via built-in Python HTTP server (`api_fastapi.py` adapter ready if `fastapi` is installed)."})
        for fj in [j for j in self.get_robustness_jobs() if j["status"] == "failed"]:
            pending_ops.append({"severity": "error", "item": f"Experiment {fj['job_id']} failed: {fj['error']}"})

        sites = []
        if len(self.data) > 0:
            for s in ["cleveland", "hungarian", "switzerland", "va"]:
                sub = self.data[self.data["site"] == s]
                if len(sub) == 0:
                    continue
                sites.append({
                    "site": s,
                    "rows": int(len(sub)),
                    "disease_rate": round(float(sub["target"].mean()), 3),
                    "missing_pct": round(float(sub[FEATURES].isna().mean().mean() * 100), 1),
                })

        dataset_options = []
        if len(self.data) > 0:
            dataset_options = [
                {"key": "uci_all", "label": f"UCI Multi-Site Combined ({len(self.data)} rows)"},
                {"key": "cleveland", "label": "UCI Cleveland (270 rows)"},
                {"key": "hungarian", "label": "UCI Hungarian (294 rows)"},
                {"key": "switzerland", "label": "UCI Switzerland (123 rows)"},
                {"key": "va", "label": "UCI VA Long Beach (200 rows)"},
            ]
        if self.ext_df is not None:
            dataset_options.append({"key": "external_z_alizadeh", "label": f"External Z-Alizadeh Sani ({len(self.ext_df)} rows)"})
        for k, up in self.uploaded_datasets.items():
            dataset_options.append({"key": k, "label": f"Uploaded: {up['name']} ({len(up['df'])} rows)"})

        idx_tfidf = self.get_rag_index("tfidf") if self.docs else None
        active_m = self.settings.get("active_model")
        active_ver = MODEL_CATALOG[active_m]["version"] if (active_m and active_m in MODEL_CATALOG) else None

        uncertainty_payload = None
        if active_m and len(self.data) > 0 and eval_error is None:
            try:
                uncertainty_payload = self.evaluate_uncertainty({
                    "model": active_m,
                    "regime": "loso_cross_site",
                    "threshold": self.settings["threshold"],
                })
            except Exception:
                uncertainty_payload = None

        default_insp = None
        if len(self.data) > 0:
            try:
                default_insp = self.inspect_dataset(self.settings.get("active_dataset") or "uci_all")
            except Exception:
                default_insp = None

        dataset_audit = audit_uci_dataset(self.data, self.ext_df) if len(self.data) > 0 else None

        return {
            "api_version": "2.1",
            "workspace": {
                "active_model": active_m,
                "active_model_version": active_ver,
                "active_dataset": self.settings.get("active_dataset"),
                "dataset_rows": int(len(self.data)),
                "eval_ready": eval_error is None and len(evals_json["loso_cross_site"]) > 0,
                "artifact_files": artifact_files,
                "pending_ops": pending_ops,
                "activity_log": self.activity_log,
                "capabilities": {
                    "faiss": HAS_FAISS,
                    "sbert": self._has_sbert,
                    "shap_pkg": self._has_shap_pkg,
                    "xgboost": self._has_xgboost,
                    "lightgbm": self._has_lightgbm,
                    "fastapi": self._has_fastapi,
                    "sqlite_persistence": True,
                },
            },
            "models": {
                "catalog": MODEL_CATALOG,
                "runtime": self._model_meta,
                "evals": evals_json,
                "llm_weights": self.llm_payload,
            },
            "datasets": {
                "options": dataset_options,
                "sites": sites,
                "default_inspection": default_insp,
                "audit": dataset_audit,
            },
            "cardiac_modalities": CARDIAC_MODALITIES,
            "results": {
                "step7_summary": self._read_csv_safe("results/step7_summary.csv"),
                "step7_weights": self._read_csv_safe("results/step7_weights.csv"),
                "step8_abstention": self._read_csv_safe("results/step8_abstention.csv"),
                "step9_shift_raw": self._read_csv_safe("results/step9_shift_raw.csv"),
                "step11_rag": self._read_csv_safe("results/step11_rag_sensitivity_real.csv"),
                "step12_external": self._read_csv_safe("results/step12_external.csv"),
            },
            "uncertainty": uncertainty_payload,
            "robustness_jobs": self.get_robustness_jobs(),
            "predictions": self.prediction_history,
            "rag": {
                "docs": [{"name": n, "words": len(t.split())} for n, t in self.docs.items()],
                "index_status": {
                    "n_docs": len(self.docs),
                    "n_chunks_default": len(idx_tfidf.chunks) if idx_tfidf else 0,
                    "vector_engine": idx_tfidf.vector_engine if idx_tfidf else "unavailable",
                    "faiss_available": HAS_FAISS,
                    "sbert_available": self._has_sbert,
                },
                "history": self.rag_history,
            },
            "settings": self.settings,
        }
