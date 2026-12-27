"""Phases 1, 2 & 7: Baseline snapshot, data quality audit, and unsupervised external domain-shift analysis."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from model_training.task_registry import get_task_spec, list_supported_task_ids
from model_training.trainer import load_phase4_config, load_task_artifacts


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def capture_baseline_snapshot(snapshot_path: Path, root_dir: Path | None = None) -> dict[str, Any]:
    """Capture frozen baseline Phase 4 metrics ONCE before optimization replaces selected models."""
    if snapshot_path.is_file():
        return json.loads(snapshot_path.read_text(encoding="utf-8"))

    root = root_dir or PROJECT_ROOT
    snap: dict[str, Any] = {
        "captured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tasks": {},
    }
    for tid in list_supported_task_ids(include_exploratory=True):
        meta_p = root / "saved_models" / tid / "selected_model" / "model_metadata.json"
        if not meta_p.is_file():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        tm = meta.get("test_metrics_at_selected_threshold") or {}
        vm = meta.get("validation_metrics") or {}
        ext = (meta.get("external_validation") or {}).get("metrics_at_frozen_threshold")
        snap["tasks"][tid] = {
            "model_name": meta.get("model_name"),
            "model_version": meta.get("model_version"),
            "selected_threshold": meta.get("selected_threshold"),
            "split_counts": meta.get("split_counts"),
            "cv_roc_auc_mean": meta.get("cv_roc_auc_mean"),
            "validation_metrics": vm,
            "test_metrics": tm,
            "external_validation_metrics": ext,
        }

    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    return snap


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 8) -> float:
    """Unsupervised Population Stability Index across covariate bins."""
    qs = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, qs))
    if len(edges) < 3:
        return 0.0
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    e_pct = np.clip(e_counts / max(len(expected), 1), 1e-4, 1.0)
    a_pct = np.clip(a_counts / max(len(actual), 1), 1e-4, 1.0)
    return round(float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct))), 4)


def run_data_quality_and_shift_audit(
    opt_cfg: dict[str, Any],
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit duplicates, missingness, imbalance, collinearity, skew, and external hospital shift."""
    root = root_dir or PROJECT_ROOT
    p4_cfg = load_phase4_config(root / "configs" / "phase4_training.json")
    baseline = capture_baseline_snapshot(root / opt_cfg["paths"]["baseline_snapshot"], root_dir=root)

    task_audits: dict[str, Any] = {}
    for tid in list_supported_task_ids(include_exploratory=True):
        spec = get_task_spec(tid)
        data = load_task_artifacts(spec, p4_cfg, root)
        X_tr, y_tr = data["X_train"], data["y_train"]
        X_va, y_va = data["X_val"], data["y_val"]
        X_te, y_te = data["X_test"], data["y_test"]
        feat_names: list[str] = data["feature_names"]
        split_meta = data["split_metadata"]

        # Collinearity pairs on train ONLY
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(X_tr, rowvar=False)
        high_corr_count = 0
        top_corr_pairs: list[dict[str, Any]] = []
        if corr.ndim == 2:
            n_f = corr.shape[0]
            for i in range(n_f):
                for j in range(i + 1, n_f):
                    val = corr[i, j]
                    if np.isfinite(val) and abs(val) >= 0.85:
                        high_corr_count += 1
                        if len(top_corr_pairs) < 5:
                            top_corr_pairs.append(
                                {"f1": feat_names[i], "f2": feat_names[j], "pearson_r": round(float(val), 4)}
                            )

        # Near-zero-variance count on train
        stds = np.std(X_tr, axis=0)
        near_zero_var = [feat_names[i] for i, s in enumerate(stds) if s < 1e-6]

        # Missingness indicators present
        miss_inds = [f for f in feat_names if "missingindicator" in f]

        task_audits[tid] = {
            "n_train": int(len(y_tr)),
            "n_val": int(len(y_va)),
            "n_test": int(len(y_te)),
            "n_transformed_features": int(X_tr.shape[1]),
            "train_pos_rate": round(float(np.mean(y_tr)), 4),
            "val_pos_rate": round(float(np.mean(y_va)), 4),
            "test_pos_rate": round(float(np.mean(y_te)), 4),
            "leakage_checks": split_meta.get("leakage_checks", {}),
            "high_collinearity_pairs_ge_085": high_corr_count,
            "sample_high_corr_pairs": top_corr_pairs,
            "near_zero_variance_features": near_zero_var,
            "missing_indicator_count": len(miss_inds),
            "baseline_test": (baseline["tasks"].get(tid) or {}).get("test_metrics"),
        }

    # Detailed Phase 7 Unsupervised External Shift Investigation (UCI Harmonized Train vs Tehran Covariates)
    ext_shift_report: dict[str, Any] = {}
    harm_spec = get_task_spec("heart_disease_harmonized_external")
    harm_data = load_task_artifacts(harm_spec, p4_cfg, root)
    if harm_data["external_data"] is not None:
        X_ext, y_ext = harm_data["external_data"]
        f_names = harm_data["feature_names"]
        cov_shifts: list[dict[str, Any]] = []
        for idx, fname in enumerate(f_names):
            tr_col = harm_data["X_train"][:, idx]
            ex_col = X_ext[:, idx]
            ks = ks_2samp(tr_col, ex_col)
            cov_shifts.append(
                {
                    "feature": fname,
                    "uci_train_mean": round(float(np.mean(tr_col)), 4),
                    "tehran_mean": round(float(np.mean(ex_col)), 4),
                    "ks_stat": round(float(ks.statistic), 4),
                    "ks_pvalue": round(float(ks.pvalue), 6),
                    "psi": _compute_psi(tr_col, ex_col),
                }
            )
        ext_shift_report = {
            "source_train_n": int(len(harm_data["y_train"])),
            "external_tehran_n": int(len(y_ext)),
            "source_cad_prevalence": round(float(np.mean(harm_data["y_train"])), 4),
            "tehran_cad_prevalence_report_only": round(float(np.mean(y_ext)), 4),
            "covariate_shifts": cov_shifts,
            "root_causes": [
                "Label/cohort prevalence shift: Tehran referral angiography cohort has 71.3% CAD vs ~55% in pooled UCI.",
                "Measurement definition mismatch: UCI 'exang' captures exercise stress-test angina (~33% positive), while Tehran 'Exertional CP' captures outpatient symptom history (~60% positive).",
                "Missingness artifact mismatch: UCI has missing 'fbs_gt_120' indicators whereas Tehran has 0% missingness; tree models splitting on missingness/age boundaries fail to transfer.",
            ],
        }

    # Multisite hospital heterogeneity audit from cleaned CSV
    multisite_csv = root / "datasets" / "processed" / "uci_heart_disease_cleaned.csv"
    site_audit: dict[str, Any] = {}
    if multisite_csv.is_file():
        uci_df = pd.read_csv(multisite_csv).dropna(subset=["target_cad"])
        for site_name, grp in uci_df.groupby("site"):
            site_audit[str(site_name)] = {
                "n": int(len(grp)),
                "cad_rate": round(float(grp["target_cad"].mean()), 4),
                "chol_missing_pct": round(float(grp["chol"].isna().mean() * 100.0), 1),
                "ca_missing_pct": round(float(grp["ca"].isna().mean() * 100.0), 1),
                "thal_missing_pct": round(float(grp["thal"].isna().mean() * 100.0), 1),
            }

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline_snapshot": baseline["tasks"],
        "task_data_quality": task_audits,
        "multisite_hospital_heterogeneity": site_audit,
        "external_domain_shift_audit": ext_shift_report,
    }
    out_j = root / opt_cfg["paths"]["audit_json"]
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    _write_audit_markdown(audit, root / opt_cfg["paths"]["audit_md"])
    return audit


def _write_audit_markdown(audit: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# ShiftGuard — Baseline & Data Quality Audit",
        "",
        "## 1. Existing Baseline Performance & Dataset Profile",
        "",
        "| Task | Baseline Model | Train / Val / Test | Test Acc | Bal Acc | Sens / Spec | ROC-AUC | Leakage Checks | High Corr Pairs |",
        "| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :--- | ---: |",
    ]
    for tid, qa in audit["task_data_quality"].items():
        b = audit["baseline_snapshot"].get(tid) or {}
        tm = b.get("test_metrics") or {}
        sens = tm.get("recall_sensitivity")
        spec = tm.get("specificity")
        ss = f"{sens:.3f} / {spec:.3f}" if sens is not None and spec is not None else "N/A"
        leak_ok = "Clean (0 overlap)" if qa["leakage_checks"].get("patient_id_overlap", 0) == 0 else "Review"
        lines.append(
            f"| `{tid}` | `{b.get('model_name')}` | {qa['n_train']} / {qa['n_val']} / {qa['n_test']} | "
            f"{tm.get('accuracy')} | {tm.get('balanced_accuracy')} | {ss} | {tm.get('roc_auc')} | "
            f"{leak_ok} | {qa['high_collinearity_pairs_ge_085']} |"
        )

    ext = audit.get("external_domain_shift_audit") or {}
    if ext:
        lines.extend(
            [
                "",
                "## 2. External Validation Shift (`UCI Harmonized` vs `Tehran Z-Alizadeh Sani`)",
                "",
                f"- **CAD Prevalence:** Source UCI `{ext['source_cad_prevalence']}` (`n={ext['source_train_n']}`) vs Tehran `{ext['tehran_cad_prevalence_report_only']}` (`n={ext['external_tehran_n']}`)",
                "",
                "| Encoded Feature | UCI Mean | Tehran Mean | KS Stat | PSI |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in ext.get("covariate_shifts", []):
            lines.append(
                f"| `{row['feature']}` | {row['uci_train_mean']} | {row['tehran_mean']} | {row['ks_stat']} | {row['psi']} |"
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
