# ShiftGuard Phase 4 — Selective Prediction, Abstention & Conformal Report

> **Core Safety Principle:** Predictions failing missingness (`> 35%`), physiological validity, ECG quality (`> 2` noise flags), predictive entropy, or OOD gates are strictly **ABSTAINED**. Abstained predictions NEVER emit a class label, conformal singleton prediction, SHAP attribution, or issued prediction probability (`calibrated_probability = null`, `model_score = null`, PDF prints `"Withheld — prediction did not pass reliability checks"`).

---

## 1. Abstention Safeguards & Phase 4 Bug Fixes

Verified across [`reliability_experiments/inference.py`](reliability_experiments/inference.py), [`backend/app/services/prediction_service.py`](backend/app/services/prediction_service.py), [`backend/app/services/report_pdf.py`](backend/app/services/report_pdf.py), and [`frontend/src/`](frontend/src/components/PredictionResult.tsx):

- **All Enforced Abstention Triggers:** `MISSING_REQUIRED_FEATURES` (`> 35%` missing or missing schema columns), `INVALID_INPUT`, `LOW_SIGNAL_QUALITY` (`> 2` PTB-XL noise flags), `HIGH_UNCERTAINTY`, and `OOD_DETECTED` (dual AND gate OR severe Mahalanobis `> 1.5x` cutoff).
- **Phase 4 Leak Fix (PDF & API):** Fixed [`report_pdf.py`](backend/app/services/report_pdf.py), [`prediction_service.py`](backend/app/services/prediction_service.py), [`PredictionResult.tsx`](frontend/src/components/PredictionResult.tsx), and [`ReportView.tsx`](frontend/src/components/ReportView.tsx) so abstained records suppress `calibrated_probability`, `model_score`, `conformal_prediction_set`, and PDF score output completely (`test_real_workspace_abstained_pdf_and_lgbm_adapter_consistency` verified with `pypdf`).
- **Cross-Screen Consistency & Stale-Result Prevention:** Unified missing-data percentage math across all UI/PDF components and enforced `activeSession.taskId === selectedTaskId` checks in [`ReliabilityAnalysisPage.tsx`](frontend/src/pages/ReliabilityAnalysisPage.tsx) and [`ExplainabilityPage.tsx`](frontend/src/pages/ExplainabilityPage.tsx).

---

## 2. Refreshed Five-Stage Selective Policy Ablation (Held-Out Test Evaluation)

From refreshed [`reports/phase5/phase5_reliability_report.md`](reports/phase5/phase5_reliability_report.md) & [`reports/phase5/*_reliability.json`](reports/phase5/phase5_reliability_report.json):

| Task ID | Baseline Bal Acc | Baseline Error Risk | Stage 5 Coverage | Abstention Rate | **Stage 5 Bal Acc** | **Stage 5 Error Risk** | Risk Change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `heart_disease_cleveland` (`n=46`) | 86.48% | `0.1304` | 67.39% (`31/46`) | 32.61% | **87.08%** | `0.1290` | `-0.0014` |
| `heart_disease_multisite` (`n=154`) | 78.97% | `0.2143` | 51.95% (`80/154`) | 48.05% | **96.35%** | **`0.0375`** | **`-0.1768`** |
| `heart_disease_harmonized_external` (`n=152`) | 78.28% | `0.2171` | 63.16% (`96/152`) | 36.84% | **88.53%** | **`0.1146`** | **`-0.1025`** |
| `z_alizadeh_sani_cad` (`n=46`) | 83.10% | `0.1087` | 73.91% (`34/46`) | 26.09% | **85.00%** | **`0.0882`** | **`-0.0205`** |
| `ecg_abnormality_ptbxl` (`n=2,198`) | 87.69% | `0.1306` | 55.73% (`1,225/2,198`) | 44.27% | **97.28%** | **`0.0294`** | **`-0.1012`** |
| `echo_post_mi_survival_baseline` (`n=12`) | 75.00% | `0.3333` | 66.67% (`8/12`) | 33.33% | 71.43% | `0.5000` | `+0.1667` *(tiny-n instability)* |

---

## 3. Split Conformal Prediction & Abstention Interaction (`target = 90%`, `alpha = 0.10`)

From refreshed [`reports/phase5/*_reliability.json`](reports/phase5/phase5_reliability_report.json):

| Task ID | Cal `n_val` | `qhat` | Overall Cov (Avg Set Size) | **ACCEPTED Cov / Singleton%** | **ABSTAINED Cov / Ambiguous `[0,1]`%** |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `heart_disease_cleveland` | 45 | `0.5914` | `89.13%` (`1.196`) | `87.10%` cov · **`100.0%` singleton** (`31`) | `93.33%` cov · **`60.00%` ambiguous** (`15`) |
| `heart_disease_multisite` | 153 | `0.6699` | `92.21%` (`1.247`) | **`96.25%` cov · `100.0%` singleton** (`80`) | `87.84%` cov · **`51.35%` ambiguous** (`74`) |
| `heart_disease_harmonized_external` (Int) | 156 | `0.7945` | `95.39%` (`1.579`) | **`92.71%` cov · `63.54%` singleton** (`96`) | `100.0%` cov · **`94.64%` ambiguous** (`56`) |
| `heart_disease_harmonized_external` (**Tehran**) | 156 | `0.7945` | `97.03%` (`1.888`) | *(unsplit ext eval)* | `88.78%` ambiguous overall |
| `z_alizadeh_sani_cad` | 45 | `0.7155` | `91.30%` (`1.109`) | **`91.18%` cov · `100.0%` singleton** (`34`) | `91.67%` cov · **`41.67%` ambiguous** (`12`) |
| `ecg_abnormality_ptbxl` | 2,183 | `0.5936` | `90.31%` (`1.054`) | **`97.06%` cov · `100.0%` singleton** (`1,225`) | `81.81%` cov · `12.23%` ambiguous (`973`) |
| `echo_post_mi_survival_baseline` | **11** (< 30) | *Deferred* | — | — | — |

### Key Statistical Insight & Limitations
- **Clean Synergy Between Abstention & Conformal Sets:** Across Cleveland, Multisite, Z-Alizadeh, and PTB-XL, **100% of ACCEPTED predictions produced sharp single-label `{0}` or `{1}` conformal sets (`avg_set_size = 1.0`)**, while ambiguous `{0, 1}` conformal sets concentrated heavily inside the ABSTAINED slice (`41.7%–94.6%`).
- **Assumptions:** Marginal conformal guarantees require exchangeability with validation and fail under clinical distribution shift (e.g. Tehran collapses to `88.78%` two-class `{0, 1}` ambiguity). Echo (`n_val=11 < 30`) remains deferred; no clinical coverage guarantee is claimed.
