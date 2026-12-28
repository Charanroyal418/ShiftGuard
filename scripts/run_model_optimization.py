"""Unified ShiftGuard ML Optimization Runner (Iteration 2: Waveforms + Tabular Ensembles + Forensics + Phase 5/6)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from data_processing.ecg_preprocessing import run_ecg_preprocessing
from data_processing.tabular_preprocessing import run_tabular_preprocessing
from explainability.pipeline import run_all_phase6_xai
from model_optimization.audit import capture_baseline_snapshot, run_data_quality_and_shift_audit
from model_optimization.forensics import (
    compute_coverage_accuracy_frontier,
    investigate_cleveland_regression,
    investigate_cross_hospital_generalization,
)
from model_optimization.optimizer import load_optimization_config, run_complete_optimization
from model_optimization.ptbxl_waveform import inspect_compute_environment, run_ptbxl_waveform_and_fusion
from model_training.task_registry import list_supported_task_ids
from reliability_experiments.pipeline import run_all_phase5_reliability


def _capture_pre_iter2_snapshot(out_path: Path, root: Path) -> dict:
    """Preserve the exact pre-Iteration-2 on-disk selected models before Iteration 2 updates them."""
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))
    snap: dict = {"captured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "tasks": {}}
    for tid in list_supported_task_ids(include_exploratory=True):
        meta_p = root / "saved_models" / tid / "selected_model" / "model_metadata.json"
        if not meta_p.is_file():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        snap["tasks"][tid] = {
            "model_name": meta.get("model_name"),
            "candidate_label": meta.get("candidate_label"),
            "model_version": meta.get("model_version"),
            "selected_threshold": meta.get("selected_threshold"),
            "test_metrics": meta.get("test_metrics_at_selected_threshold"),
            "test_metrics_default": meta.get("test_metrics_at_default_threshold"),
            "external_validation": (meta.get("external_validation") or {}).get("metrics_at_frozen_threshold"),
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    return snap


def _verify_fastapi_backend_sync(root: Path) -> dict:
    """Smoke-check FastAPI startup, model registry, metric sync, XAI, and live prediction (Step 8)."""
    from fastapi.testclient import TestClient
    from backend.app.main import create_app

    results: dict = {"status": "ok", "checks": {}}
    with TestClient(create_app()) as client:
        h = client.get("/api/v1/health")
        t = client.get("/api/v1/tasks")
        results["checks"]["health_status"] = h.status_code
        results["checks"]["tasks_status"] = t.status_code
        tasks_data = t.json() if t.status_code == 200 and isinstance(t.json(), list) else []
        results["checks"]["models_loaded"] = sum(1 for row in tasks_data if isinstance(row, dict) and row.get("model_loaded"))

        perf_sync: dict = {}
        for tid in list_supported_task_ids(include_exploratory=True):
            pr = client.get(f"/api/v1/models/{tid}/performance")
            xr = client.get(f"/api/v1/models/{tid}/global-explanation")
            meta_p = root / "saved_models" / tid / "selected_model" / "model_metadata.json"
            disk_meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
            api_acc = (pr.json().get("test_metrics_at_selected_threshold") or {}).get("accuracy") if pr.status_code == 200 else None
            disk_acc = (disk_meta.get("test_metrics_at_selected_threshold") or {}).get("accuracy")
            perf_sync[tid] = {
                "perf_http": pr.status_code,
                "xai_http": xr.status_code,
                "api_model_version": pr.json().get("model_version") if pr.status_code == 200 else None,
                "matches_disk_accuracy": api_acc == disk_acc,
            }
        results["checks"]["performance_and_xai_sync"] = perf_sync

        # Live end-to-end prediction smoke check on Cleveland & Multisite synthetic examples
        pred_checks: dict = {}
        for tid in ("heart_disease_cleveland", "heart_disease_multisite"):
            sch = client.get(f"/api/v1/models/{tid}/schema")
            ex = (sch.json().get("synthetic_example_case") or {}).get("features", {}) if sch.status_code == 200 else {}
            resp = client.post(
                "/api/v1/predict",
                json={"task_id": tid, "features": ex, "include_explanation": True, "include_evidence": False},
            )
            pred_checks[tid] = {
                "http_status": resp.status_code,
                "prediction_status": resp.json().get("prediction_status") if resp.status_code == 200 else None,
            }
        results["checks"]["live_prediction_smoke"] = pred_checks

    if results["checks"].get("models_loaded", 0) < 6 or not all(v.get("matches_disk_accuracy") for v in results["checks"]["performance_and_xai_sync"].values()):
        results["status"] = "warning_mismatch"
    return results


def _write_deliverables(
    root: Path,
    env: dict,
    iter1_snap: dict,
    comp: dict,
    cleveland_forensics: dict,
    cross_hospital: dict,
    wf_bench: dict | None,
    frontier: dict,
    backend_check: dict,
) -> tuple[Path, Path]:
    """Write consolidated Iteration 2 & Iteration 3 deliverables reports (.json + .md) strictly from observed outputs."""
    out_j2 = root / "reports" / "optimization" / "iteration2_deliverables_report.json"
    out_m2 = root / "reports" / "optimization" / "iteration2_deliverables_report.md"
    out_j3 = root / "reports" / "optimization" / "iteration3_deliverables_report.json"
    out_m3 = root / "reports" / "optimization" / "iteration3_deliverables_report.md"

    p4_summary = json.loads((root / "reports" / "phase4" / "phase4_summary.json").read_text(encoding="utf-8"))
    rows = []
    for tid in list_supported_task_ids(include_exploratory=True):
        prev_info = iter1_snap.get("tasks", {}).get(tid) or {}
        prev_m = prev_info.get("test_metrics") or {}
        tdata = p4_summary.get("supported_tasks", {}).get(tid) or {}
        new_m = tdata.get("test_metrics_at_selected_threshold") or {}
        p_acc = prev_m.get("accuracy")
        n_acc = new_m.get("accuracy")
        diff_pp = round((float(n_acc) - float(p_acc)) * 100.0, 2) if (p_acc is not None and n_acc is not None) else None

        rel_p = root / "reports" / "phase5" / f"{tid}_reliability.json"
        rel_cov, rel_bal = None, None
        if rel_p.is_file():
            rdata = json.loads(rel_p.read_text(encoding="utf-8"))
            for st in rdata.get("policy_ablation_test", []):
                if st.get("stage") == "5_combined_reliability_policy":
                    rel_cov = st.get("coverage")
                    rel_bal = st.get("balanced_accuracy")

        rows.append(
            {
                "task_id": tid,
                "previous_model": prev_info.get("candidate_label") or prev_info.get("model_name"),
                "best_algorithm": tdata.get("selected_candidate_label") or tdata.get("selected_model"),
                "previous_accuracy": p_acc,
                "new_accuracy": n_acc,
                "balanced_accuracy": new_m.get("balanced_accuracy"),
                "sensitivity": new_m.get("recall_sensitivity"),
                "specificity": new_m.get("specificity"),
                "roc_auc": new_m.get("roc_auc"),
                "test_n": new_m.get("n_samples"),
                "improvement_pp": diff_pp,
                "selective_coverage": rel_cov,
                "selective_balanced_accuracy": rel_bal,
            }
        )

    if wf_bench and isinstance(wf_bench.get("multimodal_fusion"), dict):
        fus = wf_bench["multimodal_fusion"]
        fm = fus.get("test_metrics_at_selected_threshold") or {}
        prev_ptb_info = iter1_snap.get("tasks", {}).get("ecg_abnormality_ptbxl") or {}
        prev_ptb = prev_ptb_info.get("test_metrics") or {}
        p_acc = prev_ptb.get("accuracy")
        n_acc = fm.get("accuracy")
        diff_pp = round((float(n_acc) - float(p_acc)) * 100.0, 2) if (p_acc is not None and n_acc is not None) else None
        rows.append(
            {
                "task_id": "ecg_abnormality_ptbxl_waveform_fusion",
                "previous_model": prev_ptb_info.get("candidate_label") or prev_ptb_info.get("model_name"),
                "best_algorithm": f"{fus.get('waveform_source')}+{fus.get('selected_fusion_strategy')}",
                "previous_accuracy": p_acc,
                "new_accuracy": n_acc,
                "balanced_accuracy": fm.get("balanced_accuracy"),
                "sensitivity": fm.get("recall_sensitivity"),
                "specificity": fm.get("specificity"),
                "roc_auc": fm.get("roc_auc"),
                "test_n": fm.get("n_samples"),
                "improvement_pp": diff_pp,
                "selective_coverage": None,
                "selective_balanced_accuracy": None,
            }
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "compute_environment": env,
        "deliverable_table": rows,
        "cleveland_forensics": cleveland_forensics,
        "cross_hospital_generalization": cross_hospital,
        "ptbxl_waveform_benchmark": wf_bench,
        "coverage_accuracy_frontier": frontier,
        "backend_verification": backend_check,
        "optional_packages": comp.get("optional_packages"),
    }
    out_j2.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_j3.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# ShiftGuard — Iteration 3 Advanced Optimization Deliverables",
        "",
        "## 1. Final Model Comparison Table (Previous vs. Iteration 3)",
        "",
        "| Task | Previous Model | New Model | Previous Accuracy | New Accuracy | ROC-AUC | Sensitivity | Specificity | Test N | Improvement |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        p_s = f"{r['previous_accuracy']*100:.2f}%" if r["previous_accuracy"] is not None else "N/A"
        n_s = f"{r['new_accuracy']*100:.2f}%" if r["new_accuracy"] is not None else "N/A"
        se_s = f"{r['sensitivity']*100:.2f}%" if r["sensitivity"] is not None else "N/A"
        sp_s = f"{r['specificity']*100:.2f}%" if r["specificity"] is not None else "N/A"
        au_s = f"{r['roc_auc']:.4f}" if r["roc_auc"] is not None else "N/A"
        imp_s = f"{r['improvement_pp']:+.2f} pp" if r["improvement_pp"] is not None else "N/A"
        lines.append(
            f"| `{r['task_id']}` | `{r['previous_model']}` | `{r['best_algorithm']}` | {p_s} | {n_s} | {au_s} | {se_s} | {sp_s} | {r['test_n']} | {imp_s} |"
        )

    lines.extend(
        [
            "",
            "## 2. Selective Reliability Policy Performance (With Abstention Coverage)",
            "",
            "| Task | Selective Balanced Accuracy | Accepted Coverage |",
            "| :--- | ---: | ---: |",
        ]
    )
    for r in rows:
        if r["selective_balanced_accuracy"] is not None:
            lines.append(
                f"| `{r['task_id']}` | {r['selective_balanced_accuracy']*100:.2f}% | {r['selective_coverage']*100:.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 3. FastAPI Backend Sync & Smoke Check",
            f"- **Status:** `{backend_check.get('status')}` | **Models Loaded:** `{backend_check.get('checks', {}).get('models_loaded')}`",
            "",
            "## 4. Detailed Reports",
            "- `reports/optimization/cleveland_regression_forensics.md`",
            "- `reports/optimization/cross_hospital_generalization.md`",
            "- `reports/optimization/ptbxl_waveform_benchmark.json`",
            "- `reports/optimization/coverage_accuracy_frontier.json`",
            "- `reports/optimization/before_after_comparison.md`",
            "- `reports/phase5/phase5_reliability_report.md`",
            "- `reports/phase6/phase6_xai_report.md`",
        ]
    )
    md_text = "\n".join(lines) + "\n"
    out_m2.write_text(md_text, encoding="utf-8")
    out_m3.write_text(md_text, encoding="utf-8")
    return out_m2, out_m3


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute ShiftGuard end-to-end ML model optimization pipeline (Iteration 2).")
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--skip-ecg-reprep", action="store_true", help="Skip re-extracting expanded PTB-XL+ ECG leads.")
    parser.add_argument("--skip-waveforms", action="store_true", help="Skip 100Hz WFDB waveform download & SE-ResNet1D training.")
    parser.add_argument("--tasks", nargs="+", default=None, help="Optional subset of task IDs to optimize.")
    args = parser.parse_args()

    opt_cfg = load_optimization_config(PROJECT_ROOT / "configs" / "phase_optimization.json")

    print("=== Step 0: Hardware, Memory, Disk & Package Pre-Flight ===", flush=True)
    env = inspect_compute_environment(PROJECT_ROOT)
    print(json.dumps(env, indent=2), flush=True)

    print("=== Step 1: Capturing Frozen Baseline & Iteration-1 Snapshots + Data Audit ===", flush=True)
    capture_baseline_snapshot(PROJECT_ROOT / opt_cfg["paths"]["baseline_snapshot"], root_dir=PROJECT_ROOT)
    iter1_snap = _capture_pre_iter2_snapshot(PROJECT_ROOT / "reports" / "optimization" / "iteration1_snapshot.json", PROJECT_ROOT)
    audit = run_data_quality_and_shift_audit(opt_cfg, root_dir=PROJECT_ROOT)

    if not args.skip_ecg_reprep:
        print("=== Step 2: Refreshing Leakage-Free Tabular & ECG Features ===", flush=True)
        run_tabular_preprocessing(root_dir=PROJECT_ROOT)
        ecg_res = run_ecg_preprocessing(root_dir=PROJECT_ROOT)
        print(f"  <- PTB-XL+ prepared: counts={ecg_res.get('counts')}, features={ecg_res.get('feature_count')}", flush=True)
        audit = run_data_quality_and_shift_audit(opt_cfg, root_dir=PROJECT_ROOT)

    print("=== Step 3: Cleveland Regression Forensics & Cross-Hospital Shift Study ===", flush=True)
    clev_forensics = investigate_cleveland_regression(PROJECT_ROOT)
    cross_hosp = investigate_cross_hospital_generalization(PROJECT_ROOT, seed=int(opt_cfg["random_seed"]))

    print(f"=== Step 4: Tabular + Optuna/CatBoost/LightGBM + PTB-XL Ensemble Optimization (mode={args.mode}) ===", flush=True)
    comp = run_complete_optimization(mode=args.mode, tasks_filter=args.tasks, root_dir=PROJECT_ROOT)

    wf_bench = None
    if not args.skip_waveforms:
        print(f"=== Step 5: PTB-XL 100Hz 12-Lead Waveform SE-ResNet1D + Multimodal Stacking (mode={args.mode}) ===", flush=True)
        ptb_dir = PROJECT_ROOT / "saved_models" / "ecg_abnormality_ptbxl" / "selected_model"
        oof_p = np.load(ptb_dir / "oof_probs.npy") if (ptb_dir / "oof_probs.npy").is_file() else None
        val_p = np.load(ptb_dir / "val_probs.npy") if (ptb_dir / "val_probs.npy").is_file() else None
        te_p = np.load(ptb_dir / "test_probs.npy") if (ptb_dir / "test_probs.npy").is_file() else None
        meta_ptb = json.loads((ptb_dir / "model_metadata.json").read_text(encoding="utf-8")) if (ptb_dir / "model_metadata.json").is_file() else {}
        wf_bench = run_ptbxl_waveform_and_fusion(
            tabular_oof_probs=oof_p,
            tabular_val_probs=val_p,
            tabular_test_probs=te_p,
            tabular_label=str(meta_ptb.get("candidate_label") or meta_ptb.get("model_name") or "ptbxl_tabular"),
            root_dir=PROJECT_ROOT,
            mode=args.mode,
            seed=int(opt_cfg["random_seed"]),
        )

    rel_xai_mode = "quick"
    print(f"=== Step 6: Rebuilding Phase 5 Reliability & Coverage-vs-Accuracy Frontier (mode={rel_xai_mode}) ===", flush=True)
    run_all_phase5_reliability(mode=rel_xai_mode, resume=False, root_dir=PROJECT_ROOT)
    frontier = compute_coverage_accuracy_frontier(PROJECT_ROOT)

    print(f"=== Step 7: Rebuilding Phase 6 SHAP Explainability (mode={rel_xai_mode}) ===", flush=True)
    run_all_phase6_xai(mode=rel_xai_mode, resume=False, root_dir=PROJECT_ROOT)

    print("=== Step 8: Verifying FastAPI Backend Model Loading & Metric Sync ===", flush=True)
    backend_check = _verify_fastapi_backend_sync(PROJECT_ROOT)

    _, out_m3 = _write_deliverables(PROJECT_ROOT, env, iter1_snap, comp, clev_forensics, cross_hosp, wf_bench, frontier, backend_check)
    print(f"=== ShiftGuard Iteration 3 Optimization Complete -> {out_m3} ===", flush=True)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "optional_packages": comp["optional_packages"],
                "comparison_rows": comp["comparison_rows"],
                "waveform_status": wf_bench.get("status") if isinstance(wf_bench, dict) else "skipped",
                "backend_verification": backend_check,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
