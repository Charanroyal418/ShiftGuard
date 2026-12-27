"""Lightweight local CSV + JSON experiment tracker for ShiftGuard Phase 4."""

from __future__ import annotations

import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CSV_FIELDS = [
    "experiment_id",
    "timestamp_utc",
    "task_id",
    "dataset_fingerprint",
    "mode",
    "model_name",
    "status",
    "selection_status",
    "train_duration_sec",
    "cv_roc_auc_mean",
    "val_roc_auc",
    "val_pr_auc",
    "val_balanced_accuracy",
    "val_sensitivity",
    "val_specificity",
    "test_roc_auc",
    "test_pr_auc",
    "test_balanced_accuracy",
    "test_f1",
    "selected_threshold",
    "hyperparameters_json",
    "artifact_dir",
    "error_details",
]


class LocalExperimentTracker:
    """Append and inspect experiment runs using local JSON and CSV files."""

    def __init__(self, csv_path: Path, json_path: Path) -> None:
        self.csv_path = Path(csv_path)
        self.json_path = Path(json_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_json_records(self) -> list[dict[str, Any]]:
        if not self.json_path.is_file():
            return []
        try:
            data = json.loads(self.json_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    def record(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Persist one experiment record to both JSON and CSV stores."""
        exp_id = entry.get("experiment_id") or f"EXP-{uuid.uuid4().hex[:8].upper()}"
        ts = entry.get("timestamp_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        val_m = entry.get("validation_metrics") or {}
        test_m = entry.get("test_metrics") or {}

        full_record = {
            "experiment_id": exp_id,
            "timestamp_utc": ts,
            **entry,
        }

        records = self._load_json_records()
        # Replace previous entry for exact same (task_id, model_name, mode) if re-run, else append.
        records = [
            r
            for r in records
            if not (
                r.get("task_id") == full_record.get("task_id")
                and r.get("model_name") == full_record.get("model_name")
                and r.get("mode") == full_record.get("mode")
            )
        ]
        records.append(full_record)
        self.json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

        flat_rows = []
        for r in records:
            vm = r.get("validation_metrics") or {}
            tm = r.get("test_metrics") or {}
            flat_rows.append(
                {
                    "experiment_id": r.get("experiment_id", ""),
                    "timestamp_utc": r.get("timestamp_utc", ""),
                    "task_id": r.get("task_id", ""),
                    "dataset_fingerprint": r.get("dataset_fingerprint", ""),
                    "mode": r.get("mode", ""),
                    "model_name": r.get("model_name", ""),
                    "status": r.get("status", ""),
                    "selection_status": r.get("selection_status", ""),
                    "train_duration_sec": r.get("train_duration_sec", ""),
                    "cv_roc_auc_mean": r.get("cv_roc_auc_mean", ""),
                    "val_roc_auc": vm.get("roc_auc", ""),
                    "val_pr_auc": vm.get("pr_auc", ""),
                    "val_balanced_accuracy": vm.get("balanced_accuracy", ""),
                    "val_sensitivity": vm.get("recall_sensitivity", ""),
                    "val_specificity": vm.get("specificity", ""),
                    "test_roc_auc": tm.get("roc_auc", ""),
                    "test_pr_auc": tm.get("pr_auc", ""),
                    "test_balanced_accuracy": tm.get("balanced_accuracy", ""),
                    "test_f1": tm.get("f1", ""),
                    "selected_threshold": r.get("selected_threshold", ""),
                    "hyperparameters_json": json.dumps(r.get("hyperparameters") or {}),
                    "artifact_dir": r.get("artifact_dir", ""),
                    "error_details": r.get("error_details", ""),
                }
            )

        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(flat_rows)

        return full_record
