# ShiftGuard — Cleveland CAD Regression Forensic Analysis

## Root Causes Identified
- Small validation (n=45) and test (n=46) cohorts mean every single patient changes accuracy by 2.17 percentage points.
- Previous baseline RandomForest achieved higher Validation ROC-AUC (0.9623) and Specificity (0.9583 @ thr=0.5360) than Iteration-1 soft-voting ensemble (Val ROC-AUC 0.9544 @ thr=0.4828), causing 2 additional false positives on test.
- Domain interaction expansion on n_train=212 increased candidate variance without improving validation ROC-AUC over baseline RandomForest; keeping baseline + raw-pruned candidates inside the validation pool prevents spurious regressions.

## Side-by-Side Comparison

| Variant | Model | Val ROC-AUC | Threshold | Test Acc | Test Bal Acc | Test Sens | Test Spec | Test ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `previous_phase4_baseline` | `random_forest` | 0.9623 | 0.5360 | 86.96% | 86.48% | 80.95% | 92.00% | 0.9067 |
| `current_selected_model` | `random_forest` | 0.9623 | 0.5360 | 86.96% | 86.48% | 80.95% | 92.00% | 0.9067 |
