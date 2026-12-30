# ShiftGuard Phase 3 — Hyperparameter Tuning Results

All candidate hyperparameters were searched strictly on the training split using `RandomizedSearchCV` (`scoring="roc_auc"`) inside [`model_optimization/phase3_optimiser.py`](model_optimization/phase3_optimiser.py). The validation split and held-out test split were never exposed to hyperparameter search.

---

## 1. Selected Production Model Hyperparameters (All Six Tasks)

| Task ID | Selected Model & Candidate Label | Best Hyperparameters |
| :--- | :--- | :--- |
| `heart_disease_cleveland` | `random_forest` (`existing_baseline_random_forest`) | `n_estimators=150`, `max_depth=8`, `min_samples_leaf=5` |
| `heart_disease_multisite` | `logistic_regression` (`existing_baseline_logistic_regression`) | `C=0.1` |
| `heart_disease_harmonized_external` | `soft_voting_ensemble` (`p3_soft_voting_top3` — **Promoted**) | Top-3 soft voting over: <br>1. `p3_logreg_l2_pruned` (`C=2.0`, `class_weight=None`) <br>2. `p3_extratrees_balanced` (`n_estimators=200`, `max_depth=4`, `min_samples_leaf=4`, `class_weight="balanced"`) <br>3. `p3_gradient_boosting` (`n_estimators=200`, `learning_rate=0.02`, `max_depth=2`, `min_samples_leaf=6`, `subsample=0.75`) |
| `z_alizadeh_sani_cad` | `soft_voting_ensemble` (`existing_baseline_soft_voting_ensemble`) | Top-3 ensemble members: `opt_logreg_l2_domain`, `opt_logreg_raw_pruned`, `opt_rf_rfe_selected` |
| `ecg_abnormality_ptbxl` | `xgboost` (`existing_baseline_xgboost`) | `n_estimators=420`, `max_depth=5`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.85`, `reg_lambda=2.0`, `min_child_weight=10`, `scale_pos_weight=0.774` |
| `echo_post_mi_survival_baseline` | `decision_tree` (`existing_baseline_decision_tree`) | `max_depth=3`, `min_samples_leaf=5` |

---

## 2. Full Per-Candidate Hyperparameter Log by Task

### A. `heart_disease_cleveland`
- `p3_logreg_l2_pruned`: `clf__C=0.5`, `clf__class_weight=None` (`CV AUC=0.9111`)
- `p3_logreg_l1_selected`: `clf__C=0.15`, `clf__class_weight=None` (`CV AUC=0.9105`)
- `p3_rf_mi_selected`: `clf__n_estimators=250`, `clf__max_depth=4`, `clf__min_samples_leaf=4`, `clf__class_weight=None` (`CV AUC=0.8946`)
- `p3_extratrees_balanced`: `clf__n_estimators=200`, `clf__max_depth=8`, `clf__min_samples_leaf=6`, `clf__class_weight="balanced"` (`CV AUC=0.9002`)
- `p3_svc_rbf_robust`: `clf__C=1.5`, `clf__gamma=0.02`, `clf__class_weight=None` (`CV AUC=0.8881`)
- `p3_gradient_boosting`: `clf__n_estimators=80`, `clf__learning_rate=0.02`, `clf__max_depth=3`, `clf__min_samples_leaf=10`, `clf__subsample=0.75` (`CV AUC=0.8991`)
- `p3_rf_smote_cv`: `clf__n_estimators=150`, `clf__max_depth=8`, `clf__min_samples_leaf=5` (`CV AUC=0.8901`)
- `p3_xgboost_reg`: `clf__n_estimators=100`, `clf__learning_rate=0.02`, `clf__max_depth=2`, `clf__reg_lambda=2.0`, `clf__subsample=0.8`, `clf__scale_pos_weight=1.0` (`CV AUC=0.9020`)
- `p3_lightgbm_reg`: `clf__n_estimators=100`, `clf__num_leaves=7`, `clf__max_depth=5`, `clf__learning_rate=0.03`, `clf__min_child_samples=8` (`CV AUC=0.8862`)
- `p3_catboost_reg`: `clf__iterations=150`, `clf__depth=3`, `clf__learning_rate=0.02`, `clf__l2_leaf_reg=3.0` (`CV AUC=0.9053`)
- `p3_soft_voting_top3`: members `["p3_logreg_l1_selected", "p3_logreg_l2_pruned", "p3_rf_mi_selected"]` (`CV AUC=0.9117`)

### B. `heart_disease_multisite`
- `p3_logreg_l2_pruned`: `clf__C=0.5`, `clf__class_weight=None` (`CV AUC=0.8930`)
- `p3_logreg_l1_selected`: `clf__C=0.35`, `clf__class_weight=None` (`CV AUC=0.8943`)
- `p3_rf_mi_selected`: `clf__n_estimators=150`, `clf__max_depth=4`, `clf__min_samples_leaf=2`, `clf__class_weight=None` (`CV AUC=0.8860`)
- `p3_extratrees_balanced`: `clf__n_estimators=350`, `clf__max_depth=4`, `clf__min_samples_leaf=4`, `clf__class_weight="balanced"` (`CV AUC=0.8922`)
- `p3_svc_rbf_robust`: `clf__C=1.5`, `clf__gamma=0.02`, `clf__class_weight=None` (`CV AUC=0.8968`)
- `p3_gradient_boosting`: `clf__n_estimators=140`, `clf__learning_rate=0.04`, `clf__max_depth=2`, `clf__min_samples_leaf=6`, `clf__subsample=0.9` (`CV AUC=0.8961`)
- `p3_rf_smote_cv`: `clf__n_estimators=150`, `clf__max_depth=4`, `clf__min_samples_leaf=3` (`CV AUC=0.8882`)
- `p3_xgboost_reg`: `clf__n_estimators=180`, `clf__learning_rate=0.02`, `clf__max_depth=3`, `clf__reg_lambda=2.0`, `clf__subsample=0.8`, `clf__scale_pos_weight=1.0` (`CV AUC=0.8925`)
- `p3_lightgbm_reg`: `clf__n_estimators=100`, `clf__num_leaves=7`, `clf__max_depth=5`, `clf__learning_rate=0.03`, `clf__min_child_samples=8` (`CV AUC=0.8903`)
- `p3_catboost_reg`: `clf__iterations=150`, `clf__depth=4`, `clf__learning_rate=0.02`, `clf__l2_leaf_reg=3.0` (`CV AUC=0.8985`)
- `p3_soft_voting_top3` & `p3_stacking_top3`: members `["p3_svc_rbf_robust", "p3_logreg_l2_pruned", "p3_logreg_l1_selected"]` (`CV AUC=0.8973 / 0.8976`)

### C. `heart_disease_harmonized_external`
- `p3_logreg_l2_pruned`: `clf__C=2.0`, `clf__class_weight=None` (`CV AUC=0.8205`)
- `p3_logreg_l1_selected`: `clf__C=0.35`, `clf__class_weight="balanced"` (`CV AUC=0.8195`)
- `p3_rf_mi_selected`: `clf__n_estimators=250`, `clf__max_depth=4`, `clf__min_samples_leaf=4`, `clf__class_weight=None` (`CV AUC=0.8131`)
- `p3_extratrees_balanced`: `clf__n_estimators=200`, `clf__max_depth=4`, `clf__min_samples_leaf=4`, `clf__class_weight="balanced"` (`CV AUC=0.8250`)
- `p3_svc_rbf_robust`: `clf__C=1.5`, `clf__gamma=0.05`, `clf__class_weight=None` (`CV AUC=0.8183`)
- `p3_gradient_boosting`: `clf__n_estimators=200`, `clf__learning_rate=0.02`, `clf__max_depth=2`, `clf__min_samples_leaf=6`, `clf__subsample=0.75` (`CV AUC=0.8106`)
- `p3_rf_smote_cv`: `clf__n_estimators=250`, `clf__max_depth=8`, `clf__min_samples_leaf=3` (`CV AUC=0.8033`)
- `p3_xgboost_reg`: `clf__n_estimators=100`, `clf__learning_rate=0.02`, `clf__max_depth=2`, `clf__reg_lambda=2.0`, `clf__subsample=0.8`, `clf__scale_pos_weight=1.0` (`CV AUC=0.8114`)
- `p3_lightgbm_reg`: `clf__n_estimators=100`, `clf__num_leaves=7`, `clf__max_depth=5`, `clf__learning_rate=0.03`, `clf__min_child_samples=8` (`CV AUC=0.8042`)
- `p3_catboost_reg`: `clf__iterations=150`, `clf__depth=5`, `clf__learning_rate=0.02`, `clf__l2_leaf_reg=3.0` (`CV AUC=0.8191`)
- **`p3_soft_voting_top3` (SELECTED)** & `p3_stacking_top3`: members `["p3_logreg_l2_pruned", "p3_extratrees_balanced", "p3_gradient_boosting"]` (`CV AUC=0.8226 / 0.8233`)

### D. `z_alizadeh_sani_cad`
- `p3_logreg_l2_pruned`: `clf__C=0.1`, `clf__class_weight=None` (`CV AUC=0.9255`)
- `p3_logreg_l1_selected`: `clf__C=0.15`, `clf__class_weight=None` (`CV AUC=0.9361`)
- `p3_rf_mi_selected`: `clf__n_estimators=250`, `clf__max_depth=10`, `clf__min_samples_leaf=2`, `clf__class_weight=None` (`CV AUC=0.9220`)
- `p3_extratrees_balanced`: `clf__n_estimators=200`, `clf__max_depth=8`, `clf__min_samples_leaf=2`, `clf__class_weight=None` (`CV AUC=0.9327`)
- `p3_svc_rbf_robust`: `clf__C=3.0`, `clf__gamma="auto"`, `clf__class_weight="balanced"` (`CV AUC=0.8974`)
- `p3_gradient_boosting`: `clf__n_estimators=200`, `clf__learning_rate=0.02`, `clf__max_depth=2`, `clf__min_samples_leaf=6`, `clf__subsample=0.75` (`CV AUC=0.9177`)
- `p3_rf_smote_cv`: `clf__n_estimators=250`, `clf__max_depth=8`, `clf__min_samples_leaf=3` (`CV AUC=0.9308`)
- `p3_xgboost_reg`: `clf__n_estimators=180`, `clf__learning_rate=0.02`, `clf__max_depth=3`, `clf__reg_lambda=2.0`, `clf__subsample=0.8`, `clf__scale_pos_weight=1.0` (`CV AUC=0.9193`)
- `p3_lightgbm_reg`: `clf__n_estimators=100`, `clf__num_leaves=15`, `clf__max_depth=5`, `clf__learning_rate=0.06`, `clf__min_child_samples=15` (`CV AUC=0.9045`)
- `p3_catboost_reg`: `clf__iterations=150`, `clf__depth=4`, `clf__learning_rate=0.02`, `clf__l2_leaf_reg=3.0` (`CV AUC=0.9310`)
- `p3_soft_voting_top3`: members `["p3_logreg_l2_pruned", "p3_logreg_l1_selected", "p3_rf_smote_cv"]` (`CV AUC=0.9358`)

### E. `ecg_abnormality_ptbxl`
- `p3_ptbxl_logreg_pruned`: `clf__C=0.5`, `clf__class_weight=None` (`CV AUC=0.9357`)
- `p3_ptbxl_histgb`: `max_iter=260`, `learning_rate=0.05`, `max_depth=8`, `min_samples_leaf=35`, `l2_regularization=4.0` (`CV AUC=0.9614`)
- `p3_ptbxl_mlp_pruned`: `clf__alpha=1.0`, `hidden_layer_sizes=(96, 48)`, `batch_size=256`, `early_stopping=True` (`CV AUC=0.9496`)
- `p3_ptbxl_xgboost_reg`: `n_estimators=550`, `learning_rate=0.03`, `max_depth=6`, `min_child_weight=12`, `subsample=0.8`, `colsample_bytree=0.6`, `reg_lambda=6.0`, `scale_pos_weight=0.774` (`CV AUC=0.9626`)
- `p3_ptbxl_lightgbm`: `n_estimators=550`, `num_leaves=31`, `max_depth=8`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.85`, `reg_lambda=2.0` (`CV AUC=0.9627`)
- `p3_ptbxl_catboost`: `iterations=650`, `depth=5`, `learning_rate=0.06`, `l2_leaf_reg=3.0` (`CV AUC=0.9614`)

### F. `echo_post_mi_survival_baseline`
- `p3_echo_logreg_l2`: `clf__C=0.05`, `clf__class_weight=None` (`CV AUC=0.7810`)
- `p3_echo_decision_tree_reg`: `max_depth=2`, `min_samples_leaf=5`, `class_weight=None` (`CV AUC=0.7216`)
- `p3_echo_random_forest_shallow`: `n_estimators=100`, `max_depth=3`, `min_samples_leaf=6`, `class_weight="balanced"` (`CV AUC=0.8464`)
- `p3_echo_extratrees_shallow`: `n_estimators=100`, `max_depth=3`, `min_samples_leaf=4`, `class_weight="balanced"` (`CV AUC=0.8087`)
