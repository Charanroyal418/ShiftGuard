# ShiftGuard Phase 4 — Advanced SHAP Explainability Report

> **Important Attribution Boundary:** SHAP explanations describe how a statistical model weighted its mathematical inputs to shift a score toward positive or negative class predictions. Attributions **never** prove medical causation or establish a patient's diagnosis.

---

## 1. Explainers Evaluated & Phase 4 Upgrades

Implemented and verified across [`explainability/shap_explainer.py`](explainability/shap_explainer.py), [`explainability/engine.py`](explainability/engine.py), [`explainability/text_formatter.py`](explainability/text_formatter.py), and [`explainability/reliability_explainer.py`](explainability/reliability_explainer.py):

1. **`shap_tree_explainer` (`TreeExplainer`):** Used on `RandomForestClassifier` (Cleveland, `probability` scale), `DecisionTreeClassifier` (Echo, `probability` scale), and `XGBClassifier` (PTB-XL, `log_odds` scale).
   - **Phase 4 Bug Fix:** Fixed `build_explainer_adapter` (`shap_explainer.py`) to align `LGBMClassifier` and `CatBoostClassifier` metadata (`shap_tree_explainer`, `log_odds`) with runtime execution (`test_real_workspace_abstained_pdf_and_lgbm_adapter_consistency` verified).
2. **`shap_linear_explainer` (`LinearExplainer`):** Used on `LogisticRegression` (Multisite, `log_odds` scale) using training-only background summary (`background_size = 40`).
3. **`shap_permutation` (`PermutationExplainer`):** Exact-additivity black-box Shapley explainer (`probability` scale, `max_evals = max(500, 2 * n_features + 1)`) for `soft_voting_ensemble` models (`heart_disease_harmonized_external`, `z_alizadeh_sani_cad`).
4. **Local API & UI Improvements:**
   - `ExplanationEngine.explain()` now explicitly returns `additivity_max_abs_error`, `additivity_mean_abs_error`, `top_positive_features`, and `top_negative_features` alongside `grouped_conservation_diff`.
   - `ExplainabilityPage.tsx` separates factors increasing vs lowering the predicted score, renders `additivity_max_abs_error` in Technical Details, and enforces strict task-session matching to eliminate stale cross-task charts.

---

## 2. Refreshed SHAP Quality, Consistency & Faithfulness Benchmarks

From refreshed `python scripts\run_phase6_pipeline.py --mode quick` output & [`reports/phase6/phase6_xai_report.md`](reports/phase6/phase6_xai_report.md):

| Task ID | Model | Explainer (`Scale`) | Top-3 Grouped Original Features | Max Additivity Error | Grouped Conservation Err | SHAP vs Perm Spearman | Mask Top-3 Drop | Runtime (`ms/rec`) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `heart_disease_cleveland` | `random_forest` | `shap_tree_explainer` (`probability`) | `thal`, `cp`, `ca` | `0.0` | `1.146e-06` | `0.5039` | `0.1124` | `5.513` |
| `heart_disease_multisite` | `logistic_regression` | `shap_linear_explainer` (`log_odds`) | `cp`, `chol`, `exang` | `0.0` | `1.560e-06` | `0.6436` | `0.1939` | `0.060` |
| `heart_disease_harmonized_external` | `soft_voting_ensemble` | `shap_permutation` (`probability`) | `exertional_or_exercise_angina`, `sex`, `age` | `0.0` | `1.037e-06` | `0.7685` | `0.1494` | `1934.42` |
| `z_alizadeh_sani_cad` | `soft_voting_ensemble` | `shap_permutation` (`probability`) | `Typical Chest Pain`, `Age`, `Region RWMA` | `0.0` | `3.578e-06` | `0.8626` | `0.1884` | `431.83` |
| `ecg_abnormality_ptbxl` | `xgboost` | `shap_tree_explainer` (`log_odds`) | `T_Amp_aVR`, `T_Amp_V6`, `T_Amp_V5` | `1.3e-05` | `7.322e-06` | `-0.2111` | `0.1151` | `19.77` |
| `echo_post_mi_survival_baseline` | `decision_tree` | `shap_tree_explainer` (`probability`) | `wall_motion_score`, `wall_motion_index`, `lvdd` | `0.0` | `6.670e-07` | `0.9307` | `0.0503` | `0.155` |

---

## 3. Interpretability Insights & Limitations

- **Near-Exact Conservation:** Local Shapley additivity (`0.0` to `1.3e-05`) and grouped original-feature conservation (`<= 7.3e-06`) hold across all six models, with strictly positive top-3 masking drops (`+0.050` to `+0.194`).
- **Collinearity on PTB-XL (`Spearman = -0.2111`):** High inter-lead ECG measurement correlation across `279` features dilutes single-feature permutation importance while trees allocate cumulative SHAP weight to representative ST/T leads.
- **No SHAP for Withheld/Abstained Cases:** Whenever `prediction_status != "ACCEPTED"`, `ExplanationEngine.explain()` suppresses local SHAP (`explanation_method = "none_withheld"`, `feature_contributions = []`).
- **Modality Scope:** Structured ECG and tabular ECHO variables are explained; raw 12-lead WFDB waveform saliency and EchoNet-Dynamic Grad-CAM remain deferred.
