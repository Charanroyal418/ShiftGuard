# ShiftGuard Phase 6 — Explainable AI (XAI) Report

- **Mode:** `quick` | **Explainer Version:** `shiftguard-xai-v1.0`
- **Clinical Safety Disclaimer:** All explanations reflect statistical model behavior only, not medical causation or clinical diagnosis.

## 1. Explainers, Quality & Faithfulness Across Supported Tasks

| Task | Model | Explainer (`Scale`) | Top-3 Grouped Features (`Mean |SHAP|`) | Additivity Err | SHAP vs Perm Spearman | Mask Top-3 Drop | Runtime (ms/rec) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `heart_disease_cleveland` | `random_forest` | `shap_tree_explainer` (`probability`) | thal (0.115), cp (0.075), ca (0.053) | 0.0 | 0.5039 | 0.1124 | 5.513 |
| `heart_disease_multisite` | `logistic_regression` | `shap_linear_explainer` (`log_odds`) | cp (0.693), chol (0.370), exang (0.321) | 0.0 | 0.6436 | 0.1939 | 0.06 |
| `heart_disease_harmonized_external` | `soft_voting_ensemble` | `shap_permutation` (`probability`) | exertional_or_exercise_angina (0.191), sex (0.065), age (0.058) | 0.0 | 0.7685 | 0.1494 | 1934.42 |
| `z_alizadeh_sani_cad` | `soft_voting_ensemble` | `shap_permutation` (`probability`) | Typical Chest Pain (0.159), Age (0.097), Region RWMA (0.066) | 0.0 | 0.8626 | 0.1884 | 431.833 |
| `ecg_abnormality_ptbxl` | `xgboost` | `shap_tree_explainer` (`log_odds`) | T_Amp_aVR (0.469), T_Amp_V6 (0.445), T_Amp_V5 (0.308) | 1.3e-05 | -0.2111 | 0.1151 | 19.767 |
| `echo_post_mi_survival_baseline` | `decision_tree` | `shap_tree_explainer` (`probability`) | wall_motion_score (0.196), wall_motion_index (0.132), lvdd (0.046) | 0.0 | 0.9307 | 0.0503 | 0.155 |

## 2. ECG & ECHO Modality Explainability Status

- **ECG (`ecg_abnormality_ptbxl`):** Supported via structured Uni-G intervals/axes/ST-T amplitudes + quality flags (`TreeExplainer`); raw 12-lead WFDB waveform saliency is deferred (raw signals not downloaded).
- **ECHO (`echo_post_mi_survival_baseline` / `echonet_dynamic_lvef`):** Baseline tabular measurements explained via `TreeExplainer`; video/image Grad-CAM (`EchoNet-Dynamic`) is deferred pending DUA approval.

## 3. Blocked Tasks

- **`acute_mi_vs_panic_attack`** (`blocked_clinical_data_required`): BLOCKED — CLINICAL DATA REQUIRED. ShiftGuard refuses to relabel non-CAD patients as panic attacks, substitute chronic CAD for acute AMI, or fabricate clinical labels. Requires IRB-approved acute ED registry.
- **`echonet_dynamic_lvef`** (`deferred`): Deferred pending Stanford AIMI DUA approval and video archive acquisition.
