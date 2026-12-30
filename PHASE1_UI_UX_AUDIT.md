# ShiftGuard — Phase 1 Complete UI/UX Audit & Redesign Recommendations

> **Phase 1 Scope:** Read-only UI/UX audit across all 9 pages, 16 components, stylesheets, API clients, and Vitest specs. No UI edits were made in Phase 1.

---

## 1. Current Design Assessment

### Strengths Already Built
- **Warm, Non-Cluttered Visual Foundation (`tailwind.config.js`, `index.css`):** Warm paper canvas (`#F7F6F2`), crisp white cards (`#FFFFFF`), ink navy (`#0F172A`), ocean teal (`#0D6E6E`) + soft teal (`#EBF5F4`), warm sand (`#FBF6EE`), `Inter` + `Plus Jakarta Sans` + `JetBrains Mono` typography, and tabular numeric alignment.
- **Single Global Disclaimer (`AppLayout.tsx`):** `"Academic research prototype. Not intended for medical diagnosis."` appears once in the global footer instead of spamming every page header and card.
- **Plain-English Layer & Privacy (`utils/plainEnglish.ts`, `SessionContext.tsx`):** Translates technical task IDs and model names cleanly, enforces 4-step workflow gating (`step === 4 && activeResultId`) to prevent stale results under edited forms, masks `"Not issued"` probabilities on `PredictionResult.tsx` & `ReportView.tsx`, and stores session history strictly in React memory.

---

## 2. Verified UI/UX Bugs, Inconsistencies & Friction Points

### Critical & Functional UI Bugs
1. **Stale Candidate Model Comparison Table (`ModelPerformancePage.tsx` + `backend/app/services/schema_builder.py`):**
   - `ModelPerformancePage.tsx` reads `model_comparisons` loaded from `reports/phase4/experiments.json`, which was not refreshed by `restore_stronger_baselines.py`. For **Cleveland** and **Harmonized External**, the Candidate Comparison table displays `opt_stacking_top3` as `selected` while the KPI cards show the true restored `random_forest` / `gradient_boosting` models.
2. **Misleading `"Literature Mode"` Status Badge (`SystemStatusPage.tsx:155-167`):**
   - `label={m.status === "ready" ? "Active" : "Literature Mode"}` renders `acute_mi_vs_panic_research` (`disabled_no_paired_data`) and any `"pending"` / `"index_not_built"` module as `"Literature Mode"` instead of `"Disabled"` / `"Pending"` / `"Blocked"`.
3. **Undefined Tailwind Utility `hover:bg-tealHover` (`ResearchReportsPage.tsx:77`, `ReportView.tsx:102`):**
   - `tailwind.config.js` defines `tealAccent`, not `tealHover`; the **Start Assessment** CTA and **Download Report (PDF)** button lack hover feedback.
4. **Abstained Prediction PDF Print Leak (`backend/app/services/report_pdf.py:134-150`):**
   - Even though `PredictionResult.tsx` and `ReportView.tsx` show `"Not issued"`, clicking **Download Report (PDF)** on an `ABSTAINED` assessment still prints the pre-gate probability and raw score into the PDF because the backend `PredictionResponse` leaves them populated and `report_pdf.py` only checks `is not None`.
5. **Sequential Assessment Requests with Silent Reliability Drop (`ClinicalAssessmentPage.tsx:79-101`):**
   - Submitting Step 3 fires `/api/v1/predict` followed sequentially by `/api/v1/reliability/evaluate`, swallowing errors on the second call (`rel = null`). If the second call fails, `/reliability` displays `"No active assessment to check"` despite an active assessment in session memory.

### Semantic, Scientific Accuracy & Transparency Gaps
6. **Hidden Tehran External Validation, Default `0.50` Metrics & Bootstrap CIs (`ModelPerformancePage.tsx`):**
   - `/api/v1/models/{id}/performance` already returns `external_validation` (Tehran `55.12%` Acc / `0.6488` AUC), `test_metrics_at_default_threshold`, and `test_bootstrap_ci` (`[41.7%, 91.7%]` on Echo), **none of which are rendered on the page**—preventing users from seeing domain-shift collapse and small-sample confidence intervals.
7. **SHAP Chart Ignores Scale & Mislabels Unsigned/Positive Effects (`FeatureContributionChart.tsx`, `ExplainabilityPage.tsx`):**
   - `scaleLabel` (`"probability"` vs `"log_odds"`) is accepted as a prop and **never rendered**.
   - Global SHAP (`ExplainabilityPage.tsx:222`) passes unsigned `mean_abs_shap` magnitudes (`>= 0`), yet the chart displays the local directional subtitle (`"Bars pointing right (amber-ochre) increased..."`).
   - On `echo_post_mi_survival_baseline` (`1 = alive_at_1_year_post_mi`), higher survival probability is a favorable outcome but still renders in warning-amber (`#B45309`).
8. **Overstated `"Validated"` Claim (`OverviewPage.tsx:89`):**
   - KPI subtitle states `"Validated heart disease, ECG, and ultrasound research checks"` for all 6 models, even though `echo_post_mi_survival_baseline` (`n=74`) is explicitly `exploratory_low_sample`.
9. **Unclear Outcome Wording on `PredictionResult.tsx` & `ReportView.tsx`:**
   - Displays raw backend `predicted_label` strings (`"cad_present (num > 0)"`, `"alive_at_1_year_post_mi"`, `"ABNORMAL_ECG..."`) and always phrases `PredictionResult.tsx:66` as `"likelihood for the selected assessment"`, without adapting plain-English outcome phrasing per task (`TASK_PLAIN_INFO.positiveLabel`).
   - `ReportView.tsx:150` shows `uncertainty.level` (`Low`/`Moderate`/`High`) on withheld results, whereas `PredictionResult.tsx:147` displays `"Too high / unusual"`.

### Usability, Layout & Performance Friction
10. **149-Field PTB-XL & 55-Field Z-Alizadeh Forms (`AssessmentForm.tsx`, `schema_builder.py`):**
    - `ecg_abnormality_ptbxl` dumps **149 numeric inputs** into a single uncategorized `"Heart Measurements"` section, many with double-space fallback labels (`"Hr  Global"`) and placeholder descriptions (`"Manually entered clinical parameter 'QRS_Dur_V6'"`) without physiological bounds.
    - `z_alizadeh_sani_cad` renders `55` inputs where `0/1` clinical indicators (`Typical Chest Pain`, `DM`, `HTN`, `Q Wave`, `St Elevation`, `Tinversion`, etc.) render as unbounded float inputs instead of `No (0) / Yes (1)` selectors.
11. **Initial Stepper Confusion (`ClinicalAssessmentPage.tsx:31`):**
    - Starts at `step = 2` directly on Cleveland rather than `1` (or clearly marking Step 1 active when switching), and lacks an `ErrorState` if `tasksQ.isError` on `step === 1`.
12. **Oversized Unsplit Bundle (`App.tsx`, `vite.config.ts`):**
    - Static imports of all 9 pages bundle Recharts + all views into a single `1,126.67 kB` JS asset, triggering Vite's `>500 kB` chunk warning.
13. **Minor Component Inconsistencies:**
    - `LoadingSkeleton.tsx` uses `rounded-md` + `bg-slate-200/100` (off-palette gray) instead of `bg-zinc-200` + `rounded-xl`.
    - `DifferentialResearchPage.tsx` feature availability table omits `mendeley_erbil` & `unit` columns and doesn't display `overview.clinical_safety_notice`.
    - `ReliabilityAnalysisPage.tsx:26` surfaces `"Stage 1 uncalibrated baseline"` keys and labels balanced accuracy as `"Accuracy on Accepted %"`.
    - `EvidenceExplorerPage.tsx` leaves search results empty on initial visit until clicking Search and omits DOI/PMID/license metadata in the expandable library table.

---

## 3. Page-by-Page Audit Summary

| Page | Current Strength | Primary Fixes Needed in Phase 4 |
| :--- | :--- | :--- |
| **Overview** (`/`) | Clean 3-KPI strip, overflow-free task rows, working `Start →` | Change `"Validated"` copy -> `"5 benchmark + 1 exploratory"`, add subtle quick sample CTA |
| **Patient Assessment** (`/assess`) | True 4-step Review gate, stale-result clearing, PDF export | Sub-group PTB-XL (`Global / Axis / Lead groups / Quality flags`), convert Z-Alizadeh binary flags to `Yes/No` selects, friendly `TASK_PLAIN_INFO` outcome labels |
| **Result Reliability** (`/reliability`) | 4 clear cards + Policy Ablation chart | Relabel `balanced_accuracy` accurately (`Balanced Accuracy`), humanize ablation stages, derive fallback card state cleanly even if secondary evaluate call fails |
| **What Influenced the Result?** (`/explainability`) | Withholds local SHAP on `ABSTAINED`, positive vs negative split | Show `scaleLabel` badge (`probability` vs `log-odds`), fix Global SHAP subtitle (magnitude vs direction), neutral/teal color for Echo survival |
| **Compare Medical Conditions** (`/differential`) | Side-by-side table, verified AMI vs Panic dataset catalog & compatibility verdict, hybrid literature search | Add `Zheen Erbil` & `Unit` columns to feature table, render `overview.clinical_safety_notice` |
| **Medical Research** (`/evidence`) | Safe text rendering, document deduplication, extractive notice | Pre-load default topic passages on first visit (or clear starter prompt), show DOI/PMID/license in library table |
| **How Well the Models Perform** (`/performance`) | 4 plain KPI tiles + calibration curve + confusion matrix | Fix stale `experiments.json` candidate comparison, add Tehran External Shift card, `0.50` vs selected threshold toggle, and 95% Bootstrap CIs |
| **Assessment Reports** (`/reports`) | Clean PDF/JSON/Print, withheld masking | Fix `hover:bg-tealHover` -> `hover:bg-tealAccent/90`, align uncertainty display when withheld |
| **System Health** (`/system`) | Calm 4-card overview + expandable internals | Fix `disabled_no_paired_data` badge (`"Literature Mode"` -> `"Disabled (Research Only)"`) |

---

## 4. Target Phase 4 SaaS Redesign Direction

1. **Progressive Disclosure for Complex Forms:** Split `ecg_abnormality_ptbxl` into collapsible sub-sections (`Global Intervals & Axes`, `Limb Leads (I–aVF)`, `Precordial Leads (V1–V6)`, `Recording Quality Flags`) and add JSON/CSV row quick-fill alongside `Load Sample Patient` so users are never overwhelmed by 149 consecutive inputs.
2. **Outcome-Semantic UI (`Risk` vs `Survival`):** Parameterize positive-class polarity in `TASK_PLAIN_INFO` (`higher_risk` vs `higher_survival`) so Echo survival never colors survival-enhancing factors as warnings.
3. **Performance & Bundle Hygiene:** Route-level `React.lazy` + `Suspense` and Vite `manualChunks` (`recharts`, `react-vendor`) to drop initial JS chunk below `300 kB`.
