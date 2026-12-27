# Phase 3 — Data Preprocessing, Feature Engineering & Validation

## 1. Implemented Modules & Directory Additions
- **Configuration:** [`configs/phase3_preprocessing.json`](../configs/phase3_preprocessing.json) (seed `42`, `70/15/15` split ratios, PTB-XL folds `1-8 / 9 / 10`, paths, deferral flags).
- **Feature Engineering:** [`data_processing/feature_engineering.py`](../data_processing/feature_engineering.py) — stateless scikit-learn transformers (`UCITabularFeatureEngineer`, `ZAlizadehFeatureEngineer`, `PTBXLFeatureEngineer`) and documented metadata registry.
- **Shared Pipeline Core:** [`data_processing/pipeline_utils.py`](../data_processing/pipeline_utils.py) — train-only `ColumnTransformer` builders, duplicate-signature grouping, stratified splitting, and artifact persistence (`X_{train,val,test}.npy`, `y_{train,val,test}.npy`, `preprocessor.joblib`, `feature_names.json`, `schema.json`, `label_mapping.json`, `split_metadata.json`).
- **Tabular Pipelines:** [`data_processing/tabular_preprocessing.py`](../data_processing/tabular_preprocessing.py) — produces `uci_heart_cleveland`, `uci_heart_multisite` (+ Leave-One-Site-Out plan), `z_alizadeh_sani_standalone`, and `uci_harmonized_cross_cohort` (trained on UCI train only, applied out-of-sample to external Z-Alizadeh).
- **ECG Pipeline:** [`data_processing/ecg_preprocessing.py`](../data_processing/ecg_preprocessing.py) — joins PTB-XL v1.0.3 metadata with PTB-XL+ v1.0.1 Uni-G features, checks signal-quality/physiological bounds, splits strictly by `patient_id` via PhysioNet `strat_fold`.
- **ECHO Pipeline:** [`data_processing/echo_preprocessing.py`](../data_processing/echo_preprocessing.py) — baseline `uci_echocardiogram_baseline` (excluding `survival_months`, `still_alive`, `mult`) + explicit `EchoNet-Dynamic` deferral status.
- **Quality Reports & Plots:** [`data_processing/quality_reports.py`](../data_processing/quality_reports.py) & [`reports/phase3/heart_attack_vs_panic_feasibility.md`](../reports/phase3/heart_attack_vs_panic_feasibility.md).
- **CLI Entrypoints:** `scripts/{inspect_datasets,preprocess_tabular,preprocess_ecg,preprocess_echo,validate_processed_datasets,generate_phase3_reports,run_phase3_preprocessing}.py`.
- **Tests:** [`tests/test_phase3_preprocessing.py`](../tests/test_phase3_preprocessing.py).

---

## 2. Reusing Saved Preprocessors in Phase 4+ Training & Inference
Every bundle under `datasets/processed/model_ready/<bundle_name>/` saves:
1. **`preprocessor.joblib`**: The complete fitted scikit-learn `Pipeline` (`FeatureEngineer` + `ColumnTransformer` median/missingness/scaler/one-hot encoder fitted **strictly on `train`**).
2. **`feature_names.json` & `schema.json`**: Exact ordered input/output feature contract.

During **Phase 4+ evaluation or backend API inference**, load `preprocessor.joblib` and call `.transform(new_raw_df[schema["raw_input_columns"]])` — never refit scalers or imputers on test, external, or incoming inference rows.

---

## 3. Commands to Run Phase 3 & Tests

```powershell
# Install/update dependencies (adds matplotlib if missing)
pip install -r backend\requirements.txt

# Run the complete supported Phase 3 preprocessing, validation & reporting pipeline
python scripts\run_phase3_preprocessing.py

# Run all Phase 1, Phase 2, and Phase 3 automated tests
python -m pytest tests\ -v
```
