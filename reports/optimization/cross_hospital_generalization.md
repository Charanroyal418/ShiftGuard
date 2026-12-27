# ShiftGuard — Cross-Hospital Domain Shift & External Generalization Study

## 1. Feature Definition & Population Mismatch (UCI vs. Tehran)
- **UCI CAD prevalence:** `0.5533` (`n=920`) | **Tehran CAD prevalence:** `0.7129` (`n=303`)
- **Critical Definition Finding:** Tehran `Exertional CP` is 0.0% positive across all 303 patients (vs 37.9% exercise-induced angina in UCI), AND UCI `cp==1` typical angina (referrals/symptom coding) differs sharply from Tehran `Typical Chest Pain` (54.1% positive).

## 2. Zero-Shot & Unsupervised Domain Adaptation (ZERO Tehran Target Labels Used)

| Track | Internal Test Acc | Internal AUC | Tehran Acc | Tehran Bal Acc | Tehran ROC-AUC | Clamped Saerens Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `track_a1_5feat_zero_shot_logreg` | 67.39% | 0.7627 | 50.50% | 62.53% | 0.7080 | 30.36% |
| `track_a2_5feat_unsupervised_coral` | 68.84% | 0.7627 | 62.05% | 64.80% | 0.7288 | 60.73% |
| `track_b1_expanded_shared_no_exang_zero_shot` | 78.99% | 0.8162 | 62.38% | 69.15% | 0.7826 | 35.64% |
| `track_b2_expanded_shared_unsupervised_coral` | 77.54% | 0.8264 | 36.30% | 51.89% | 0.7781 | 33.99% |
| `track_b3_expanded_continuous_only_coral` | 79.71% | 0.8185 | 60.73% | 68.33% | 0.7790 | 33.99% |
| `track_b4_expanded_domain_importance_weighted` | 78.26% | 0.8158 | 63.70% | 69.05% | 0.7518 | 37.29% |

## 3. Leave-One-Hospital-Out (LOSO) Within UCI (Train 3 Sites -> Test Held-Out Hospital)

| Held-Out Hospital | Train N | Test N | Positive Rate | Accuracy | Balanced Acc | Sensitivity | Specificity | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cleveland` | 617 | 303 | 45.9% | 77.56% | 77.79% | 80.58% | 75.00% | 0.8624 |
| `hungarian` | 626 | 294 | 36.0% | 78.23% | 79.48% | 83.96% | 75.00% | 0.8762 |
| `switzerland` | 797 | 123 | 93.5% | 70.73% | 66.90% | 71.30% | 62.50% | 0.7054 |
| `va_long_beach` | 720 | 200 | 74.5% | 73.00% | 61.89% | 84.56% | 39.22% | 0.7402 |

## 4. Target-Domain Labelled Calibration Study (Explicitly Requires 30% Labelled Target Data)
- **Platt Recalibration on 30% Tehran (`n=90`) -> 70% Holdout (`n=213`):** Acc `79.34%`, AUC `0.7854`
- **Target-Domain Retrained on Shared Schema (`n=90` -> `n=213`):** Acc `81.69%`, AUC `0.8873`
- **Conclusion:** Zero-shot transfer across UCI -> Tehran suffers from covariate shift + inverted/incompatible angina definitions (`Exertional CP=0` vs UCI `exang`, asymptomatic `cp==4` coding differences). Target-domain labelled recalibration or hospital-specific retraining materially outperforms zero-shot transfer, proving target-domain labelled calibration is clinically required before cross-hospital deployment.
