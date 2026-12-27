"""Complete Phase 6 XAI pipeline orchestrator (quick & full modes, reports, plots, artifacts)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_processing.pipeline_utils import build_feature_signature, split_train_val_test
from explainability.counterfactuals import generate_bounded_counterfactual
from explainability.engine import ExplanationEngine, save_explanation_artifacts
from explainability.feature_mapping import build_feature_mapping_table
from explainability.global_explain import compute_global_explanations
from explainability.quality import evaluate_explanation_quality
from explainability.shap_explainer import build_explainer_adapter
from explainability.visualizations import (
    plot_global_importance_comparison,
    plot_local_feature_contributions,
    plot_pdp_and_ice,
    plot_quality_and_runtime_summary,
    plot_shap_beeswarm,
)
from model_training.task_registry import BlockedTaskError, get_task_spec, list_supported_task_ids
from model_training.trainer import load_phase4_config, load_task_artifacts
from reliability_experiments.inference import load_task_reliability_artifacts
from reliability_experiments.robustness import reconstruct_raw_test_dataframe


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_phase6_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (PROJECT_ROOT / "configs" / "phase6_explainability.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _reconstruct_raw_train_df(task_id: str, raw_cols: list[str], root: Path) -> pd.DataFrame | None:
    """Reconstruct raw training dataframe deterministically for counterfactual quantile bounds."""
    if task_id in {"heart_disease_cleveland", "heart_disease_multisite"}:
        p = root / "datasets" / "processed" / "uci_heart_disease_cleaned.csv"
        if p.is_file():
            df = pd.read_csv(p).dropna(subset=["target_cad"]).copy()
            if task_id == "heart_disease_cleveland":
                df = df[df["site"] == "cleveland"].copy()
            df["_sig"] = build_feature_signature(df, raw_cols)
            strat_col = "_strat" if task_id == "heart_disease_multisite" else "target_cad"
            if task_id == "heart_disease_multisite":
                df["_strat"] = df["site"].astype(str) + "_" + df["target_cad"].astype(int).astype(str)
            tr_df, _, _ = split_train_val_test(df, target_col="target_cad", group_col="_sig", stratify_col=strat_col, random_state=42)
            return tr_df[raw_cols].reset_index(drop=True)
    if task_id == "heart_disease_harmonized_external":
        p = root / "datasets" / "processed" / "uci_heart_disease_cleaned.csv"
        if p.is_file():
            uci = pd.read_csv(p).dropna(subset=["target_cad"]).copy()
            harm = pd.DataFrame(
                {
                    "site": uci["site"],
                    "age": pd.to_numeric(uci["age"], errors="coerce"),
                    "trestbps": pd.to_numeric(uci["trestbps"], errors="coerce"),
                    "sex": uci["sex"],
                    "fbs_gt_120": uci["fbs"],
                    "exertional_or_exercise_angina": uci["exang"],
                    "target_cad": uci["target_cad"].astype(int),
                }
            )
            harm["_sig"] = build_feature_signature(harm, raw_cols)
            harm["_strat"] = harm["site"].astype(str) + "_" + harm["target_cad"].astype(str)
            tr_df, _, _ = split_train_val_test(harm, target_col="target_cad", group_col="_sig", stratify_col="_strat", random_state=42)
            return tr_df[raw_cols].reset_index(drop=True)
    if task_id == "z_alizadeh_sani_cad":
        p = root / "datasets" / "processed" / "external_z_alizadeh_sani_cleaned.csv"
        if p.is_file():
            work = pd.read_csv(p).dropna(subset=["target_cad"]).copy()
            work["Sex"] = work["Sex"].astype(str).str.strip().str.lower().replace({"fmale": "female"}).str.title()
            for col in work.select_dtypes(include=["object"]).columns:
                if col not in {"cohort", "patient_uid", "Cath"}:
                    nn = work[col].notna()
                    work.loc[nn, col] = work.loc[nn, col].astype(str).str.strip().str.lower()
            work["_sig"] = build_feature_signature(work, raw_cols)
            tr_df, _, _ = split_train_val_test(work, target_col="target_cad", group_col="_sig", random_state=42)
            return tr_df[raw_cols].reset_index(drop=True)
    return None


def run_task_explainability(
    task_id: str,
    cfg: dict[str, Any] | None = None,
    mode: str = "quick",
    resume: bool = False,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate global/local/reliability/quality XAI outputs and persist reloadable explainer artifacts."""
    root = root_dir or PROJECT_ROOT
    config = cfg or load_phase6_config(root / "configs" / "phase6_explainability.json")
    p4_cfg = load_phase4_config(root / "configs" / "phase4_training.json")
    spec = get_task_spec(task_id)

    if spec.status in {"blocked_clinical_data_required", "deferred"}:
        raise BlockedTaskError(spec.blocker_details)

    summary_path = root / config["paths"]["reports_dir"] / f"{task_id}_xai.json"
    data = load_task_artifacts(spec, p4_cfg, root)
    if resume and summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing.get("dataset_fingerprint") == data["fingerprint"] and existing.get("mode") == mode:
            return existing

    rel_arts = load_task_reliability_artifacts(task_id, root / config["paths"]["saved_models_dir"])
    bundle = rel_arts.model_bundle
    mode_cfg = config["modes"][mode]
    seed = int(config["random_seed"])
    top_k = int(config["top_k_default"])

    # 1. Feature mapping
    mapping_table = build_feature_mapping_table(
        transformed_names=data["feature_names"],
        raw_input_columns=data["raw_input_columns"],
        categorical_columns=data["schema_info"].get("categorical_columns"),
        dict_path=root / config["paths"]["feature_dictionary_csv"],
    )

    # 2. Build explainer strictly on X_train background summary (no test leakage!)
    adapter = build_explainer_adapter(
        task_id=task_id,
        model_name=bundle.model_name,
        estimator=bundle.estimator,
        X_train=data["X_train"],
        background_size=int(mode_cfg["background_size"]),
        random_state=seed,
    )

    # 3. Global interpretation on held-out val split (fallback to test ONLY if val too small for perm AUC)
    global_res = compute_global_explanations(
        estimator=bundle.estimator,
        adapter=adapter,
        X_eval=data["X_val"],
        y_eval=data["y_val"],
        transformed_names=data["feature_names"],
        mapping_table=mapping_table,
        max_samples=int(mode_cfg["global_eval_samples"]),
        perm_repeats=int(mode_cfg["permutation_repeats"]),
        compute_pdp=bool(mode_cfg["run_pdp_ice"]),
        top_k=top_k,
        random_state=seed,
    )

    # 4. Explanation quality & faithfulness evaluation on held-out val
    quality_res = evaluate_explanation_quality(
        task_id=task_id,
        model_name=bundle.model_name,
        estimator=bundle.estimator,
        adapter=adapter,
        X_train=data["X_train"],
        X_eval=data["X_val"],
        mapping_table=mapping_table,
        background_size=int(mode_cfg["background_size"]),
        eval_sample_limit=int(mode_cfg["stability_eval_samples"]),
        random_state=seed,
    )

    # 5. Save reloadable explanation artifacts under saved_models/<task_id>/explainability/
    xai_dir = root / config["paths"]["saved_models_dir"] / task_id / "explainability"
    save_explanation_artifacts(
        xai_dir=xai_dir,
        adapter=adapter,
        feature_mapping=mapping_table,
        metadata={
            "task_id": task_id,
            "model_name": bundle.model_name,
            "model_version": bundle.model_version,
            "explainer_version": config["explainer_version"],
            "explainer_method": adapter.explainer_method,
            "explained_output": adapter.explained_output,
            "output_scale": adapter.output_scale,
            "background_reference_rows": int(len(adapter.background_reference)),
            "background_source": "privacy_safe_training_subset",
            "random_seed": seed,
            "dataset_fingerprint": data["fingerprint"],
        },
        global_explanation=global_res,
    )

    # 6. Local + Reliability explanation examples via ExplanationEngine on de-identified held-out records
    engine = ExplanationEngine(saved_models_dir=root / config["paths"]["saved_models_dir"])
    raw_test_df = reconstruct_raw_test_dataframe(task_id, data["raw_input_columns"], data["X_test"], bundle.preprocessor, root_dir=root)
    raw_train_df = _reconstruct_raw_train_df(task_id, data["raw_input_columns"], root) if mode_cfg.get("run_counterfactuals") else None

    local_examples: list[dict[str, Any]] = []
    accepted_example = None
    abstained_example = None

    if raw_test_df is not None:
        n_check = min(len(raw_test_df), 25)
        batch_exps = engine.explain(
            task_id,
            raw_test_df.iloc[:n_check],
            top_k=top_k,
            include_counterfactual=False,
        )
        for row_idx, exp_item in enumerate(batch_exps):
            exp_item["deidentified_record_index"] = f"{task_id}_test_{row_idx:04d}"
            if exp_item["prediction_status"] == "ACCEPTED" and accepted_example is None:
                if raw_train_df is not None and mode_cfg.get("run_counterfactuals"):
                    exp_item = engine.explain(
                        task_id,
                        raw_test_df.iloc[row_idx].to_dict(),
                        top_k=top_k,
                        include_counterfactual=True,
                        counterfactual_ref_df=raw_train_df,
                    )
                    exp_item["deidentified_record_index"] = f"{task_id}_test_{row_idx:04d}"
                accepted_example = exp_item
            elif exp_item["prediction_status"] == "ABSTAINED" and abstained_example is None:
                abstained_example = exp_item
            if len(local_examples) < int(mode_cfg["local_example_count"]):
                local_examples.append(exp_item)
            if accepted_example is not None and abstained_example is not None and len(local_examples) >= int(mode_cfg["local_example_count"]):
                break

    # Also store one explicit INVALID_INPUT demonstration example cleanly
    invalid_demo = engine.explain(task_id, {"missing_col": 1.0}, top_k=top_k)

    # 7. Generate publication-quality PNG plots strictly from real outputs
    plots_dir = root / config["paths"]["plots_dir"]
    plots = {
        "global_importance": plot_global_importance_comparison(
            task_id,
            bundle.model_name,
            global_res["all_grouped_original_features"],
            plots_dir / f"{task_id}_global_importance.png",
        ),
        "shap_beeswarm": plot_shap_beeswarm(
            task_id,
            bundle.model_name,
            global_res["shap_matrix_sample"],
            global_res["X_sample"],
            data["feature_names"],
            plots_dir / f"{task_id}_shap_beeswarm.png",
        ),
    }
    if accepted_example is not None:
        plots["local_waterfall"] = plot_local_feature_contributions(
            task_id,
            bundle.model_name,
            accepted_example,
            plots_dir / f"{task_id}_local_contributions.png",
            top_n=top_k,
        )
    pdp_p = plot_pdp_and_ice(task_id, bundle.model_name, global_res["pdp_ice"], plots_dir / f"{task_id}_pdp_ice.png")
    if pdp_p:
        plots["pdp_ice"] = pdp_p

    clean_global = {k: v for k, v in global_res.items() if k not in {"shap_matrix_sample", "X_sample"}}
    task_report = {
        "experiment_id": f"XAI-{uuid.uuid4().hex[:8].upper()}",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task_id": task_id,
        "mode": mode,
        "model_name": bundle.model_name,
        "model_version": bundle.model_version,
        "dataset_fingerprint": data["fingerprint"],
        "explainer_method": adapter.explainer_method,
        "output_scale": adapter.output_scale,
        "global_explanation": clean_global,
        "quality_and_faithfulness": quality_res,
        "local_examples": {
            "accepted_example": accepted_example,
            "abstained_example": abstained_example,
            "invalid_input_example": invalid_demo,
            "sample_batch_count": len(local_examples),
        },
        "saved_explainability_dir": str(xai_dir),
        "plots": plots,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(task_report, indent=2), encoding="utf-8")
    return task_report


def run_all_phase6_xai(
    cfg: dict[str, Any] | None = None,
    mode: str = "quick",
    resume: bool = False,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Run complete Phase 6 XAI pipeline across all supported tasks + blocked disclosures."""
    root = root_dir or PROJECT_ROOT
    config = cfg or load_phase6_config(root / "configs" / "phase6_explainability.json")
    engine = ExplanationEngine(saved_models_dir=root / config["paths"]["saved_models_dir"])

    supported_reports: dict[str, Any] = {}
    quality_map: dict[str, dict[str, Any]] = {}
    for tid in list_supported_task_ids(include_exploratory=True):
        print(f"=== Running Phase 6 Explainability: {tid} (mode={mode}) ===", flush=True)
        rep = run_task_explainability(tid, cfg=config, mode=mode, resume=resume, root_dir=root)
        supported_reports[tid] = rep
        quality_map[tid] = rep["quality_and_faithfulness"]

    quality_plot = plot_quality_and_runtime_summary(
        quality_map, root / config["paths"]["plots_dir"] / "phase6_quality_and_runtime.png"
    )

    blocked_outputs = {}
    for tid in ("acute_mi_vs_panic_attack", "echonet_dynamic_lvef"):
        spec = get_task_spec(tid)
        blocked_outputs[tid] = {
            "status": spec.status,
            "reason": spec.blocker_details,
            "engine_response": engine.explain(tid, {"age": 52}),
        }

    master = {
        "phase": 6,
        "mode": mode,
        "explainer_version": config["explainer_version"],
        "supported_tasks": supported_reports,
        "blocked_or_deferred_tasks": blocked_outputs,
        "cross_task_quality_plot": quality_plot,
    }
    reports_dir = root / config["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "phase6_xai_report.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    write_phase6_markdown_report(master, reports_dir / "phase6_xai_report.md")
    return master


def write_phase6_markdown_report(master: dict[str, Any], out_path: Path) -> Path:
    """Write human-readable Phase 6 XAI comparison and faithfulness report."""
    lines = [
        "# ShiftGuard Phase 6 — Explainable AI (XAI) Report",
        "",
        f"- **Mode:** `{master.get('mode')}` | **Explainer Version:** `{master.get('explainer_version')}`",
        "- **Clinical Safety Disclaimer:** All explanations reflect statistical model behavior only, not medical causation or clinical diagnosis.",
        "",
        "## 1. Explainers, Quality & Faithfulness Across Supported Tasks",
        "",
        "| Task | Model | Explainer (`Scale`) | Top-3 Grouped Features (`Mean |SHAP|`) | Additivity Err | SHAP vs Perm Spearman | Mask Top-3 Drop | Runtime (ms/rec) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for tid, rep in master.get("supported_tasks", {}).items():
        q = rep["quality_and_faithfulness"]
        g = rep["global_explanation"]
        top3 = ", ".join(f"{r['feature']} ({r['mean_abs_shap']:.3f})" for r in g["top_grouped_original_features"][:3])
        lines.append(
            f"| `{tid}` | `{rep['model_name']}` | `{rep['explainer_method']}` (`{rep['output_scale']}`) | "
            f"{top3} | {q['additivity_max_abs_error']} | {g['agreement_metrics']['shap_vs_permutation_spearman']} | "
            f"{q['faithfulness_top3_pos_mask_mean_prob_drop']} | {q['runtime_ms_per_sample']} |"
        )

    lines.extend(["", "## 2. ECG & ECHO Modality Explainability Status", ""])
    lines.append("- **ECG (`ecg_abnormality_ptbxl`):** Supported via structured Uni-G intervals/axes/ST-T amplitudes + quality flags (`TreeExplainer`); raw 12-lead WFDB waveform saliency is deferred (raw signals not downloaded).")
    lines.append("- **ECHO (`echo_post_mi_survival_baseline` / `echonet_dynamic_lvef`):** Baseline tabular measurements explained via `TreeExplainer`; video/image Grad-CAM (`EchoNet-Dynamic`) is deferred pending DUA approval.")

    lines.extend(["", "## 3. Blocked Tasks", ""])
    for tid, b in master.get("blocked_or_deferred_tasks", {}).items():
        lines.append(f"- **`{tid}`** (`{b['status']}`): {b['reason']}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
