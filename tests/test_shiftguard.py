"""Comprehensive unit and integration tests for ShiftGuard."""

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from audit import audit_uci_dataset, compute_distribution_shift_stats
from cardiac_modules import assess_acute_symptoms
from load_data import load_all
from pipeline import FEATURES, make_preprocessor
from rag import Index
from ui_backend import ShiftGuardBackend


class TestShiftGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls.tmp_dir.name, "test_shiftguard.db")
        cls.models_dir = os.path.join(cls.tmp_dir.name, "models")
        cls.backend = ShiftGuardBackend(db_path=cls.db_path, models_dir=cls.models_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_01_dataset_loading_and_audit(self):
        df = load_all(os.path.join(ROOT, "data", "raw"))
        self.assertEqual(len(df), 887)
        self.assertTrue(set(FEATURES).issubset(df.columns))
        # Ensure impossible zero cholesterol in Switzerland was converted to NaN
        switz = df[df["site"] == "switzerland"]
        self.assertEqual(int((switz["chol"] == 0).sum()), 0)

        audit = audit_uci_dataset(df, self.backend.ext_df)
        self.assertEqual(audit["rows"], 887)
        self.assertEqual(audit["features_count"], 13)
        self.assertEqual(len(audit["site_audit"]), 4)
        self.assertGreater(len(audit["missing_clinical_groups"]), 0)

    def test_02_preprocessing_no_leakage(self):
        df = self.backend.data
        tr = df[df["site"] != "va"].copy()
        te = df[df["site"] == "va"].copy()
        prep = make_preprocessor()
        prep.fit(tr[FEATURES], tr["target"])
        X_te = prep.transform(te[FEATURES])
        self.assertEqual(X_te.shape[0], len(te))
        self.assertFalse(np.isnan(X_te).any())

    def test_03_prediction_complete_missing_and_invalid(self):
        # Complete valid input
        res_ok = self.backend.predict({
            "model": "WeightedSVM_LLM",
            "patient": {
                "age": 62, "sex": 1, "cp": 4, "trestbps": 152, "chol": 274,
                "fbs": 1, "restecg": 2, "thalach": 118, "exang": 1,
                "oldpeak": 2.6, "slope": 2, "ca": 2, "thal": 7,
            },
            "threshold": 0.65,
        })
        self.assertIn(res_ok["status"], ("generated", "high_uncertainty", "abstained"))
        self.assertEqual(len(res_ok["shap"]), 13)
        self.assertTrue(res_ok["is_calibrated"])

        # Heavy missing input should trigger abstention
        res_miss = self.backend.predict({
            "model": "WeightedSVM_LLM",
            "patient": {"age": 52, "sex": 0, "cp": 3},
            "threshold": 0.70,
        })
        self.assertTrue(res_miss["abstained"])
        self.assertEqual(res_miss["missing_count"], 10)
        self.assertEqual(len(res_miss["imputation_report"]), 10)

        # Invalid out-of-range age should raise ValueError
        with self.assertRaises(ValueError):
            self.backend.predict({"model": "LogReg", "patient": {"age": 12}})

    def test_04_model_persistence_and_tuning(self):
        res_fit = self.backend.train_model_action({"model": "LogReg", "train_scope": "all", "persist": True})
        self.assertTrue(res_fit["meta"]["artifact_saved"])
        self.assertTrue(os.path.exists(self.backend._artifact_path("LogReg")))

        res_tune = self.backend.tune_model_action({"model": "LogReg", "train_scope": "all"})
        self.assertEqual(res_tune["meta"]["status"], "tuned")
        self.assertIn("model__C", res_tune["meta"]["best_params"])

    def test_05_uncertainty_evaluation(self):
        u_low = self.backend.evaluate_uncertainty({"model": "WeightedSVM_LLM", "regime": "loso_cross_site", "threshold": 0.55})
        u_high = self.backend.evaluate_uncertainty({"model": "WeightedSVM_LLM", "regime": "loso_cross_site", "threshold": 0.85})
        self.assertGreaterEqual(u_low["coverage"], u_high["coverage"])
        self.assertIn("brier_full", u_low)
        self.assertIn("ece_full", u_low)

    def test_06_distribution_shift_and_csv_upload(self):
        tr = self.backend.data[self.backend.data["site"] == "cleveland"]
        te = self.backend.data[self.backend.data["site"] == "va"]
        ks = compute_distribution_shift_stats(tr, te)
        self.assertEqual(len(ks), 6)

        csv_sample = self.backend.data[FEATURES + ["target"]].head(15).to_csv(index=False)
        insp = self.backend.upload_dataset({"filename": "unit_test.csv", "csv_text": csv_sample})
        self.assertTrue(insp["schema_valid"])
        self.assertEqual(insp["rows"], 15)

    def test_07_acute_symptom_safety(self):
        urgent = assess_acute_symptoms({
            "chest_discomfort": True,
            "sweating": True,
            "ecg_interpreted": False,
            "troponin_interpreted": False,
        })
        self.assertEqual(urgent["triage_level"], "urgent_emergency_guidance")
        self.assertIn("panic attack", urgent["guidance"].lower())
        self.assertEqual(len(urgent["pending_clinical_checks"]), 2)

    def test_08_rag_grounding_and_insufficient_evidence(self):
        idx = Index(backend="tfidf", size=200, overlap=40, folder=os.path.join(ROOT, "data", "docs"))
        good = idx.search("high cholesterol LDL atherosclerosis plaque", k=3, min_score=0.08)
        self.assertGreater(len(good), 0)

        off_topic = self.backend.rag_chat({"query": "quantum chromodynamics lattice spacing", "backend": "tfidf"})
        self.assertTrue(off_topic["insufficient_evidence"])
        self.assertEqual(len(off_topic["sources"]), 0)

    def test_09_bootstrap_payload_structure(self):
        boot = self.backend.get_bootstrap_payload()
        self.assertIn("workspace", boot)
        self.assertIn("models", boot)
        self.assertIn("datasets", boot)
        self.assertIn("cardiac_modalities", boot)
        self.assertIn("GradBoost", boot["models"]["catalog"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
