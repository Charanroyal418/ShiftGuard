"""Shared leakage-free splitting, scikit-learn preprocessing builders, and model-ready artifact writers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_processing.splits import verify_no_group_overlap


def load_phase3_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load Phase 3 preprocessing JSON configuration from configs/phase3_preprocessing.json."""
    root = Path(__file__).resolve().parents[1]
    path = config_path or (root / "configs" / "phase3_preprocessing.json")
    return json.loads(path.read_text(encoding="utf-8"))


def cast_categoricals_to_str(X: Any) -> pd.DataFrame:
    """Top-level picklable helper converting categorical columns to string while preserving missingness."""
    df = pd.DataFrame(X).copy()
    for col in df.columns:
        series = df[col]
        is_na = series.isna()
        df[col] = series.astype(str)
        df.loc[is_na, col] = "MISSING"
    return df


def coerce_raw_df_to_fitted_schema(df: pd.DataFrame, preprocessor: Any) -> pd.DataFrame:
    """Align JSON/API numeric and categorical dtypes (e.g., 1 -> '1.0') to match the fitted ColumnTransformer."""
    work = df.copy()
    ct = preprocessor.named_steps.get("column_transformer") if hasattr(preprocessor, "named_steps") else None
    if ct is None:
        return work

    for name, trans, cols in ct.transformers_:
        if name == "cat":
            ohe = trans.named_steps.get("encoder") if hasattr(trans, "named_steps") else None
            cats_list = getattr(ohe, "categories_", []) if ohe is not None else []
            for idx, col in enumerate(cols):
                if col not in work.columns:
                    continue
                learned = {str(c) for c in cats_list[idx]} if idx < len(cats_list) else set()
                new_vals: list[Any] = []
                for val in work[col].tolist():
                    if pd.isna(val) or val == "":
                        new_vals.append(np.nan)
                        continue
                    s_val = str(val).strip()
                    if s_val in learned:
                        new_vals.append(s_val)
                    else:
                        try:
                            f_str = str(float(s_val))
                            i_str = str(int(float(s_val))) if float(s_val).is_integer() else f_str
                            if f_str in learned:
                                new_vals.append(f_str)
                            elif i_str in learned:
                                new_vals.append(i_str)
                            else:
                                new_vals.append(val)
                        except (TypeError, ValueError):
                            new_vals.append(val)
                work[col] = pd.Series(new_vals, index=work.index, dtype="object")
        elif name == "num":
            for col in cols:
                if col in work.columns:
                    work[col] = pd.to_numeric(work[col], errors="coerce")
    return work


def build_tabular_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    feature_engineer: Any = None,
) -> Pipeline:
    """Construct an unfitted scikit-learn Pipeline (optional feature engineer + ColumnTransformer).

    - Numeric features: median imputation fitted ONLY on train + MissingIndicator + StandardScaler.
    - Categorical features: explicit 'MISSING' category imputation + OneHotEncoder(handle_unknown='ignore').
    """
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("to_str", FunctionTransformer(cast_categoricals_to_str, feature_names_out="one-to-one")),
                ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    col_tf = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=True)
    steps: list[tuple[str, Any]] = []
    if feature_engineer is not None:
        steps.append(("feature_engineering", feature_engineer))
    steps.append(("column_transformer", col_tf))
    return Pipeline(steps=steps)


def build_feature_signature(df: pd.DataFrame, feature_cols: Iterable[str]) -> pd.Series:
    """Build deterministic row-wise feature signature string to detect and group duplicate profiles."""
    cols = [c for c in feature_cols if c in df.columns]
    return df[cols].fillna("__NA__").astype(str).agg("|".join, axis=1)


def split_train_val_test(
    df: pd.DataFrame,
    target_col: str,
    group_col: str | None = None,
    stratify_col: str | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform reproducible stratified or group-aware 70/15/15 split with overlap assertions."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    work = df.dropna(subset=[target_col]).reset_index(drop=True)
    strat_series = work[stratify_col] if stratify_col and stratify_col in work.columns else work[target_col]
    # Guard against ultra-rare strata (<2 members) falling back cleanly to target_col stratification.
    if strat_series.value_counts().min() < 2:
        strat_series = work[target_col]

    holdout_ratio = val_ratio + test_ratio
    val_fraction_of_holdout = val_ratio / holdout_ratio

    use_groups = (
        group_col is not None
        and group_col in work.columns
        and work[group_col].notna().all()
        and work[group_col].duplicated().any()
    )

    if use_groups:
        n_outer = max(2, int(round(1.0 / holdout_ratio)))
        if n_outer <= work[group_col].nunique() and work[target_col].nunique() >= 2:
            sgkf = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=random_state)
            train_idx, holdout_idx = next(sgkf.split(work, work[target_col], groups=work[group_col]))
        else:
            gss = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=random_state)
            train_idx, holdout_idx = next(gss.split(work, work[target_col], groups=work[group_col]))

        train_df = work.iloc[train_idx].copy()
        holdout_df = work.iloc[holdout_idx].copy()
        verify_no_group_overlap(train_df[group_col], holdout_df[group_col])

        if holdout_df[group_col].nunique() >= 2:
            gss2 = GroupShuffleSplit(n_splits=1, test_size=1.0 - val_fraction_of_holdout, random_state=random_state + 1)
            v_idx, t_idx = next(gss2.split(holdout_df, holdout_df[target_col], groups=holdout_df[group_col]))
            val_df = holdout_df.iloc[v_idx].copy()
            test_df = holdout_df.iloc[t_idx].copy()
        else:
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - val_fraction_of_holdout, random_state=random_state + 1)
            v_idx, t_idx = next(sss2.split(holdout_df, holdout_df[target_col]))
            val_df = holdout_df.iloc[v_idx].copy()
            test_df = holdout_df.iloc[t_idx].copy()
        verify_no_group_overlap(train_df[group_col], val_df[group_col])
        verify_no_group_overlap(train_df[group_col], test_df[group_col])
        verify_no_group_overlap(val_df[group_col], test_df[group_col])
        return train_df, val_df, test_df

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=random_state)
    train_idx, holdout_idx = next(sss1.split(work, strat_series))
    train_df = work.iloc[train_idx].copy()
    holdout_df = work.iloc[holdout_idx].copy()

    holdout_strat = (
        holdout_df[stratify_col]
        if stratify_col and stratify_col in holdout_df.columns and holdout_df[stratify_col].value_counts().min() >= 2
        else holdout_df[target_col]
    )
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - val_fraction_of_holdout, random_state=random_state + 1)
    v_idx, t_idx = next(sss2.split(holdout_df, holdout_strat))
    val_df = holdout_df.iloc[v_idx].copy()
    test_df = holdout_df.iloc[t_idx].copy()

    if group_col and group_col in work.columns:
        verify_no_group_overlap(train_df[group_col], val_df[group_col])
        verify_no_group_overlap(train_df[group_col], test_df[group_col])
        verify_no_group_overlap(val_df[group_col], test_df[group_col])
    return train_df, val_df, test_df


def extract_feature_names(pipeline: Pipeline, fallback_count: int) -> list[str]:
    """Extract clean output feature names from fitted preprocessing pipeline."""
    col_tf = pipeline.named_steps.get("column_transformer")
    if col_tf is not None and hasattr(col_tf, "get_feature_names_out"):
        return [str(name) for name in col_tf.get_feature_names_out()]
    return [f"f_{i}" for i in range(fallback_count)]


def save_model_ready_bundle(
    output_dir: Path,
    dataset_key: str,
    X_train_raw: pd.DataFrame,
    X_val_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    fitted_pipeline: Pipeline,
    schema_info: dict[str, Any],
    label_mapping: dict[str, Any],
    split_metadata: dict[str, Any],
    config_snapshot: dict[str, Any],
) -> dict[str, Any]:
    """Transform splits strictly using pre-fitted pipeline and persist standardized Phase 3 artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train_t = np.asarray(fitted_pipeline.transform(X_train_raw), dtype=np.float32)
    X_val_t = np.asarray(fitted_pipeline.transform(X_val_raw), dtype=np.float32)
    X_test_t = np.asarray(fitted_pipeline.transform(X_test_raw), dtype=np.float32)
    feature_names = extract_feature_names(fitted_pipeline, X_train_t.shape[1])

    np.save(output_dir / "X_train.npy", X_train_t)
    np.save(output_dir / "X_val.npy", X_val_t)
    np.save(output_dir / "X_test.npy", X_test_t)
    np.save(output_dir / "y_train.npy", np.asarray(y_train, dtype=np.int64))
    np.save(output_dir / "y_val.npy", np.asarray(y_val, dtype=np.int64))
    np.save(output_dir / "y_test.npy", np.asarray(y_test, dtype=np.int64))

    # Also save labeled DataFrames with transformed column names (excluding PII/IDs) for inspection & SHAP.
    pd.DataFrame(X_train_t, columns=feature_names).assign(target=y_train).to_csv(output_dir / "train_transformed.csv", index=False)
    pd.DataFrame(X_val_t, columns=feature_names).assign(target=y_val).to_csv(output_dir / "val_transformed.csv", index=False)
    pd.DataFrame(X_test_t, columns=feature_names).assign(target=y_test).to_csv(output_dir / "test_transformed.csv", index=False)

    joblib.dump(fitted_pipeline, output_dir / "preprocessor.joblib")
    (output_dir / "feature_names.json").write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    (output_dir / "schema.json").write_text(json.dumps(schema_info, indent=2), encoding="utf-8")
    (output_dir / "label_mapping.json").write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")
    (output_dir / "split_metadata.json").write_text(json.dumps(split_metadata, indent=2), encoding="utf-8")
    (output_dir / "config_snapshot.json").write_text(json.dumps(config_snapshot, indent=2), encoding="utf-8")

    return {
        "dataset_key": dataset_key,
        "output_dir": str(output_dir),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_shape": list(X_train_t.shape),
        "val_shape": list(X_val_t.shape),
        "test_shape": list(X_test_t.shape),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
    }
