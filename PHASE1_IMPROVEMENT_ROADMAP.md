# ShiftGuard — Phase 1 Master Improvement Roadmap

> **Purpose:** Sequenced, evidence-backed execution plan across Phase 2 (Critical Fixes & Integrity), Phase 3 (ML Optimization & Domain Adaptation), Phase 4 (UI/UX SaaS Polish), and Phase 5 (Final Verification & Cleanup). **Await user approval before executing Phase 2.**

---

## Recommended Execution Order

```
Phase 2: Critical Reliability, PDF & Data-Sync Fixes
   │
   ▼
Phase 3: ML Model Generalization, Calibration & PTB-XL Optimization
   │
   ▼
Phase 4: UI/UX SaaS Polish, Complex Form Ergonomics & Code Splitting
   │
   ▼
Phase 5: Full-Stack Verification, Cleanup & Final Documentation
```

---

## Phase 2 — Critical Bugs, Abstention Safety & Artifact Sync (Highest Priority)

1. **Prevent Abstained Probability/Score Leakage (`inference.py`, `prediction_service.py`, `report_pdf.py`):**
   - Mask `calibrated_probability` and `raw_score` / `model_score` from top-level clinical summary fields when `prediction_status != "ACCEPTED"` (or move pre-gate internals explicitly into an optional `debug_internal_scores` block excluded from standard PDF output).
   - Fix `report_pdf.py:134-150` so `ABSTAINED` PDFs print `"Predicted Probability: Not issued (Prediction withheld)"` rather than `"XX.X% (raw score: ...)"`.
2. **Fix Missingness Fallback & Schema Symmetry (`report_pdf.py`, `prediction_service.py`, `schemas/prediction.py`):**
   - Fix `report_pdf.py:90-94` truthiness bug (`if "missing_features" in qual and qual["missing_features"] is not None:` instead of `or`) and handle `INVALID_SCHEMA` omitted keys using expected schema column count.
   - Add a typed Pydantic `response_model` to `POST /api/v1/reliability/evaluate` and include optional `input_quality` in `ExplainResponse`.
3. **Sync `reports/phase4/experiments.json` & Stale Documentation:**
   - Update `restore_stronger_baselines.py` (or write a sync pass) so `reports/phase4/experiments.json` matches the active restored `selected_model/` artifacts for `heart_disease_cleveland` and `heart_disease_harmonized_external`.
   - Reconcile `MODEL_RELIABILITY_REPORT.md` (`z_alizadeh_sani_cad` model name + PTB-XL `97.29%` consistency) and `PROJECT_STATUS.md`.
4. **Fix Immediate Frontend Bugs:**
   - Fix `hover:bg-tealHover` -> `hover:bg-tealAccent/90` in `ResearchReportsPage.tsx` and `ReportView.tsx`.
   - Fix `SystemStatusPage.tsx` module badge mapping (`disabled_no_paired_data` -> `"Disabled (Research Only)"`, `"pending"` -> `"Pending"`).
   - Add `tasksQ.isError` handling on Step 1 in `ClinicalAssessmentPage.tsx` and preserve a single-request or fault-tolerant `ReliabilityPanel` fallback if `/reliability/evaluate` fails.

---

## Phase 3 — ML Model Performance, Calibration & Generalization Optimization

All optimization must enforce strict patient/duplicate grouping, train-only preprocessing, and validation-only selection:

1. **PTB-XL (`ecg_abnormality_ptbxl` — Current `86.94%` / `0.9500` ROC-AUC):**
   - Execute memory-bounded Iteration-3 modeling (`LightGBM`, `CatBoost`, `XGBoost`, regularized `MLP`/Stacking) + low-RAM `100 Hz` `SE-ResNet1D` waveform extraction and multimodal stacking fusion (`run_ptbxl_waveforms_only.py` with chunked memmap batching to stay safely within `8 GB` RAM).
   - Prune redundant collinear pairs (`617` high-corr pairs) to stabilize feature importance (currently `-0.2111` SHAP-vs-perm Spearman) and tune operating point for stronger abnormal ECG sensitivity (`>= 0.85`).
2. **Harmonized External & Tehran Adaptation (`heart_disease_harmonized_external` — Current `79.61%` int / `55.12%` Tehran):**
   - Promote the empirically verified **expanded shared schema excluding `exang`** + continuous-only CORAL + unsupervised importance weighting (which improved zero-shot Tehran AUC from `0.6488 -> 0.7826` and accuracy from `55.12% -> 62.05–63.70%` in `cross_hospital_generalization.md` with zero Tehran labels).
   - Evaluate whether single-detector OOD flagging (Mahalanobis **OR** Isolation Forest, or adaptive threshold calibration) improves `GENUINE_EXTERNAL_TEHRAN_OOD` detection beyond `0.5823` AUROC (`2.64%` TPR).
3. **Multi-Site UCI (`heart_disease_multisite` — Current `78.57%`, LOSO Switz `70.73%` / VA `73.00%`):**
   - Evaluate hospital-stratified `StratifiedGroupKFold` CV and models trained **without** site-leaking `missingindicator_*` columns (reducing `Switzerland`/`VA` hospital overfitting) alongside regularized GBDT/CatBoost/LogReg ensembles and `0.50` / balanced threshold evaluation.
4. **Z-Alizadeh Sani (`z_alizadeh_sani_cad` — Current `89.13%` acc, `69.23%` spec) & Cleveland (`heart_disease_cleveland` — Current `86.96%`):**
   - Reduce Z-Alizadeh dimensionality (`82 -> ~18–25` features via nested-CV L1/mRMR) to close the specificity gap (`69.23%` on `n_neg=13`).
   - Run `10x5` repeated stratified nested CV on Cleveland (`n_train=212`) to prevent single-split validation overfitting and compare regularized ExtraTrees / Calibrated LogReg / ElasticNet ensembles.
   - Fix Phase 5 small-`n` calibration overfitting: enforce minimum validation improvement margin before selecting `platt_sigmoid` / `temperature_scaling` over `uncalibrated` (fixes `z_alizadeh_sani_cad` & `echo_post_mi_survival_baseline` ECE degradations).
5. **Echo Post-MI Survival (`echo_post_mi_survival_baseline` — Current `66.67%` @ `0.125` vs `83.33%` @ `0.50`):**
   - Prevent threshold overfitting (`0.125` on `n_val=11`) via Bayesian-prior/bounded threshold range (`[0.30, 0.70]`) and smooth probabilistic baseline (`LogisticRegression` / small `RandomForest`) so selective abstention improves rather than worsens error risk (`0.333 -> 0.500`).

---

## Phase 4 — UI/UX SaaS Polish, Ergonomics & Performance

1. **Performance Page Upgrades (`ModelPerformancePage.tsx`):**
   - Surface Tehran `external_validation` panel, `0.50` vs. `selected` threshold metric toggle, and 95% Bootstrap CIs clearly inside an intuitive comparison section + Technical Details.
2. **Explainability Chart Accuracy (`FeatureContributionChart.tsx`, `ExplainabilityPage.tsx`):**
   - Render `scaleLabel` (`Probability` vs `Log-Odds`), separate unsigned Global SHAP layout from signed Local SHAP subtitles, and support positive survival polarity (`Echo`) without warning-amber coloring.
3. **Ergonomic Forms for High-Dimensional Models (`schema_builder.py`, `AssessmentForm.tsx`, `plainEnglish.ts`):**
   - Organize `ecg_abnormality_ptbxl` (`149` fields) into collapsible domain sections (`Global Summary`, `Limb Leads`, `Precordial Leads`, `Quality Flags`) with sensible clinical descriptions.
   - Convert `z_alizadeh_sani_cad` `0/1` clinical flags into clean `No / Yes` `<select>` controls and expand `FEATURE_FRIENDLY_NAMES`.
4. **Bundle Code Splitting & Polish (`App.tsx`, `vite.config.ts`, `LoadingSkeleton.tsx`, `DifferentialResearchPage.tsx`):**
   - Introduce `React.lazy` + `Suspense` route splitting + Vite `manualChunks` (`recharts`, `react-vendor`) to eliminate the `1.1 MB` bundle warning.
   - Match `LoadingSkeleton.tsx` colors to `#F7F6F2` warm neutral palette; enrich `DifferentialResearchPage.tsx` feature table with `Zheen Erbil` & `unit` columns.

---

## Phase 5 — Verification, Hygiene & Final Documentation

1. Remove or archive dead legacy folder `ShiftGuard/` (after verifying nothing depends on it).
2. Run full backend `pytest tests\ -v` (targeting zero failures + adding regression tests for abstained PDF probability masking and `experiments.json` sync).
3. Run `npm run build` (verify `<500 kB` chunking) + `npm test` + full Desktop/Tablet/Mobile Chrome E2E verification across all 9 routes (including `/differential` AMI vs. Panic live API view).
4. Refresh `README.md`, `MODEL_PERFORMANCE_REPORT.md`, `MODEL_RELIABILITY_REPORT.md`, and `FINAL_PROJECT_COMPLETION_REPORT.md` strictly from verified outputs.
