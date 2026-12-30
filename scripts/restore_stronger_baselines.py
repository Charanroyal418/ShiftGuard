"""Validation-only helper restoring stronger previous Phase 4 baselines without test peeking."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_optimization.optimizer import sync_phase4_master_reports
from model_training.task_registry import list_supported_task_ids


def _val_score(meta_path: Path) -> tuple[float, float]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    vm = meta.get("validation_metrics") or {}
    thr_sel = (meta.get("threshold_selection") or {}).get("validation_at_selected") or vm
    return float(vm.get("roc_auc") or 0.0), float(thr_sel.get("balanced_accuracy") or 0.0)


def main() -> int:
    restored: list[str] = []
    for tid in list_supported_task_ids(include_exploratory=True):
        task_dir = PROJECT_ROOT / "saved_models" / tid
        sel_dir = task_dir / "selected_model"
        bak_dir = task_dir / "previous_phase4_baseline"
        sel_meta = sel_dir / "model_metadata.json"
        bak_meta = bak_dir / "model_metadata.json"
        if not sel_meta.is_file() or not bak_meta.is_file():
            continue

        sel_auc, sel_bal = _val_score(sel_meta)
        bak_auc, bak_bal = _val_score(bak_meta)
        if (bak_auc > sel_auc) or (abs(bak_auc - sel_auc) < 1e-6 and bak_bal > sel_bal):
            shutil.rmtree(sel_dir)
            shutil.copytree(bak_dir, sel_dir)
            meta = json.loads((sel_dir / "model_metadata.json").read_text(encoding="utf-8"))
            summary_p = PROJECT_ROOT / "reports" / "phase4" / f"{tid}_summary.json"
            if summary_p.is_file():
                sdata = json.loads(summary_p.read_text(encoding="utf-8"))
                sdata["selected_model"] = meta.get("model_name")
                sdata["selected_candidate_label"] = meta.get("candidate_label") or f"baseline_{meta.get('model_name')}"
                sdata["selected_model_version"] = meta.get("model_version")
                sdata["threshold_selection"] = meta.get("threshold_selection")
                sdata["test_metrics_at_selected_threshold"] = meta.get("test_metrics_at_selected_threshold")
                sdata["test_metrics_at_default_threshold"] = meta.get("test_metrics_at_default_threshold")
                sdata["test_bootstrap_95ci"] = meta.get("test_bootstrap_95ci")
                restored_mname = meta.get("model_name")
                for c in sdata.get("candidates", []):
                    c_name = str(c.get("model_name") or "")
                    c["selection_status"] = "selected" if (c_name == restored_mname or c_name == f"baseline_{restored_mname}") else "candidate"
                summary_p.write_text(json.dumps(sdata, indent=2), encoding="utf-8")
            restored.append(f"{tid}: restored baseline (Val AUC {bak_auc:.4f} > {sel_auc:.4f})")

    sync_phase4_master_reports(PROJECT_ROOT)
    print(json.dumps({"restored_by_validation": restored}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
