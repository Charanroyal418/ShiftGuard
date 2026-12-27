# ShiftGuard — Baseline & Data Quality Audit

## 1. Existing Baseline Performance & Dataset Profile

| Task | Baseline Model | Train / Val / Test | Test Acc | Bal Acc | Sens / Spec | ROC-AUC | Leakage Checks | High Corr Pairs |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :--- | ---: |
| `heart_disease_cleveland` | `random_forest` | 212 / 45 / 46 | 0.869565 | 0.864762 | 0.810 / 0.920 | 0.906667 | Clean (0 overlap) | 8 |
| `heart_disease_multisite` | `logistic_regression` | 613 / 153 / 154 | 0.785714 | 0.789672 | 0.756 / 0.824 | 0.909542 | Clean (0 overlap) | 25 |
| `heart_disease_harmonized_external` | `gradient_boosting` | 612 / 156 / 152 | 0.796053 | 0.796623 | 0.753 / 0.840 | 0.861558 | Clean (0 overlap) | 3 |
| `z_alizadeh_sani_cad` | `logistic_regression` | 212 / 45 / 46 | 0.891304 | 0.831002 | 0.970 / 0.692 | 0.911422 | Clean (0 overlap) | 20 |
| `ecg_abnormality_ptbxl` | `xgboost` | 17414 / 2183 / 2198 | 0.844859 | 0.856111 | 0.765 / 0.947 | 0.926786 | Clean (0 overlap) | 617 |
| `echo_post_mi_survival_baseline` | `decision_tree` | 51 / 11 / 12 | 0.666667 | 0.75 | 1.000 / 0.500 | 0.78125 | Clean (0 overlap) | 1 |

## 2. External Validation Shift (`UCI Harmonized` vs `Tehran Z-Alizadeh Sani`)

- **CAD Prevalence:** Source UCI `0.5523` (`n=612`) vs Tehran `0.7129` (`n=303`)

| Encoded Feature | UCI Mean | Tehran Mean | KS Stat | PSI |
| :--- | ---: | ---: | ---: | ---: |
| `num__age` | 0.0 | 0.5313 | 0.1978 | 0.2631 |
| `num__trestbps` | -0.0 | -0.1991 | 0.1264 | 0.3188 |
| `num__missingindicator_trestbps` | 0.0 | -0.2917 | 0.0784 | 0.0 |
| `cat__sex_0.0` | 0.2092 | 0.4191 | 0.21 | 0.0 |
| `cat__sex_1.0` | 0.7908 | 0.5809 | 0.21 | 0.0 |
| `cat__fbs_gt_120_0.0` | 0.7533 | 0.7096 | 0.0437 | 0.0 |
| `cat__fbs_gt_120_1.0` | 0.1601 | 0.2904 | 0.1303 | 0.0 |
| `cat__fbs_gt_120_MISSING` | 0.0866 | 0.0 | 0.0866 | 0.0 |
| `cat__exertional_or_exercise_angina_0.0` | 0.5507 | 1.0 | 0.4493 | 0.0 |
| `cat__exertional_or_exercise_angina_1.0` | 0.3791 | 0.0 | 0.3791 | 0.0 |
| `cat__exertional_or_exercise_angina_MISSING` | 0.0703 | 0.0 | 0.0703 | 0.0 |
