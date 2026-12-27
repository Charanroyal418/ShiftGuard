"""Leakage-free patient-level and site-level dataset splitting utilities."""

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit


def verify_no_group_overlap(
    groups_a: pd.Series | np.ndarray,
    groups_b: pd.Series | np.ndarray,
) -> None:
    """Raise ValueError if any patient or group identifier appears in both partitions."""
    overlap = set(pd.Series(groups_a).dropna().unique()).intersection(
        set(pd.Series(groups_b).dropna().unique())
    )
    if overlap:
        sample = sorted(map(str, list(overlap)))[:5]
        raise ValueError(f"Patient/group leakage detected across splits ({len(overlap)} overlapping IDs, sample={sample}).")


def build_patient_level_split(
    df: pd.DataFrame,
    target_col: str,
    patient_col: str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a dataframe into train and test partitions without patient overlap.

    - When ``patient_col`` is present and non-null, uses ``GroupShuffleSplit`` (or
      ``StratifiedGroupKFold`` when balanced stratification is preferred) so all
      encounters/recordings from a patient stay in the same split.
    - When each row is already a distinct patient (no repeated ``patient_col``),
      falls back to ``StratifiedShuffleSplit``.
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in dataframe.")

    clean_df = df.dropna(subset=[target_col]).reset_index(drop=True)
    y = clean_df[target_col]

    if patient_col and patient_col in clean_df.columns and clean_df[patient_col].notna().all():
        has_repeats = clean_df[patient_col].duplicated().any()
        if has_repeats:
            n_splits = max(2, int(round(1.0 / test_size)))
            if n_splits <= clean_df[patient_col].nunique():
                sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
                train_idx, test_idx = next(sgkf.split(clean_df, y, groups=clean_df[patient_col]))
            else:
                gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
                train_idx, test_idx = next(gss.split(clean_df, y, groups=clean_df[patient_col]))

            train_df = clean_df.iloc[train_idx].copy()
            test_df = clean_df.iloc[test_idx].copy()
            verify_no_group_overlap(train_df[patient_col], test_df[patient_col])
            return train_df, test_df

    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(sss.split(clean_df, y))
    train_df = clean_df.iloc[train_idx].copy()
    test_df = clean_df.iloc[test_idx].copy()
    if patient_col and patient_col in clean_df.columns:
        verify_no_group_overlap(train_df[patient_col], test_df[patient_col])
    return train_df, test_df


def iter_leave_one_site_out(
    df: pd.DataFrame,
    site_col: str = "site",
) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Yield ``(held_out_site, train_df, test_df)`` folds across multi-center cohorts."""
    if site_col not in df.columns:
        raise KeyError(f"Site column '{site_col}' not found in dataframe.")
    for site in sorted(df[site_col].dropna().unique()):
        test_mask = df[site_col] == site
        yield str(site), df.loc[~test_mask].copy(), df.loc[test_mask].copy()
