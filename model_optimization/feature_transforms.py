"""Picklable domain-interaction, collinearity pruning, and missingness-filter transformers (train-fit only)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class ClinicalInteractionTransform(BaseEstimator, TransformerMixin):
    """Derive clinically grounded pairwise interactions and risk-burden sums strictly inside fit/transform."""

    def __init__(self, task_id: str, feature_names: list[str] | tuple[str, ...], enabled: bool = True) -> None:
        self.task_id = task_id
        self.feature_names = feature_names
        self.enabled = enabled

    def fit(self, X: Any, y: Any = None) -> "ClinicalInteractionTransform":
        self._idx = {name: i for i, name in enumerate(self.feature_names)}
        return self

    def _col(self, X_arr: np.ndarray, name: str) -> np.ndarray | None:
        i = self._idx.get(name)
        return X_arr[:, i] if i is not None and i < X_arr.shape[1] else None

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if not self.enabled:
            return X_arr

        extra: list[np.ndarray] = []

        if self.task_id in {"heart_disease_cleveland", "heart_disease_multisite"}:
            age = self._col(X_arr, "num__age")
            oldpeak = self._col(X_arr, "num__oldpeak")
            ca = self._col(X_arr, "num__ca")
            thalach = self._col(X_arr, "num__thalach")
            cp4 = self._col(X_arr, "cat__cp_4.0")
            ex1 = self._col(X_arr, "cat__exang_1.0")
            thal7 = self._col(X_arr, "cat__thal_7.0")
            sex1 = self._col(X_arr, "cat__sex_1.0")
            if age is not None and oldpeak is not None:
                extra.append(age * oldpeak)
            if cp4 is not None and ex1 is not None:
                extra.append(cp4 * ex1)
            if thal7 is not None and oldpeak is not None:
                extra.append(thal7 * oldpeak)
            if ca is not None and cp4 is not None:
                extra.append(ca * (1.0 + cp4))
            if sex1 is not None and thalach is not None:
                extra.append(sex1 * (-thalach))
            if oldpeak is not None and thalach is not None:
                extra.append(oldpeak / np.maximum(np.abs(thalach) + 2.0, 1.0))
            miss_cols = [X_arr[:, i] for i, n in enumerate(self.feature_names) if "missingindicator" in n]
            if miss_cols:
                miss_sum = np.sum(np.column_stack(miss_cols), axis=1)
                extra.append(miss_sum)
                extra.append((miss_sum >= 2.0).astype(float))

        elif self.task_id == "z_alizadeh_sani_cad":
            age = self._col(X_arr, "num__Age")
            tcp = self._col(X_arr, "num__Typical Chest Pain")
            rwma = self._col(X_arr, "num__Region RWMA")
            ef = self._col(X_arr, "num__EF-TTE")
            atyp = self._col(X_arr, "num__Atypical")
            nonang = self._col(X_arr, "num__Nonanginal")
            tinv = self._col(X_arr, "num__Tinversion")
            stdep = self._col(X_arr, "num__St Depression")
            stelev = self._col(X_arr, "num__St Elevation")
            qwave = self._col(X_arr, "num__Q Wave")
            dm = self._col(X_arr, "num__DM")
            htn = self._col(X_arr, "num__HTN")
            dlp = self._col(X_arr, "num__DLP")

            if tcp is not None and rwma is not None:
                extra.append(tcp * (1.0 + np.maximum(rwma, 0.0)))
            if age is not None and tcp is not None:
                extra.append(age * tcp)
            if ef is not None and rwma is not None:
                extra.append(rwma - ef)
            if atyp is not None and nonang is not None and tcp is not None:
                extra.append(tcp - 0.5 * (atyp + nonang))
            ecg_terms = [c for c in (tinv, stdep, stelev, qwave) if c is not None]
            if ecg_terms:
                extra.append(np.sum(np.column_stack(ecg_terms), axis=1))
            met_terms = [c for c in (dm, htn, dlp) if c is not None]
            if met_terms:
                extra.append(np.sum(np.column_stack(met_terms), axis=1))

        elif self.task_id == "heart_disease_harmonized_external":
            age = self._col(X_arr, "num__age")
            bp = self._col(X_arr, "num__trestbps")
            ang1 = self._col(X_arr, "cat__exertional_or_exercise_angina_1.0")
            sex1 = self._col(X_arr, "cat__sex_1.0")
            if age is not None and ang1 is not None:
                extra.append(age * ang1)
            if age is not None and sex1 is not None:
                extra.append(age * sex1)
            if age is not None and bp is not None:
                extra.append(age + 0.5 * bp)

        elif self.task_id == "echo_post_mi_survival_baseline":
            fs = self._col(X_arr, "num__fractional_shortening")
            wms = self._col(X_arr, "num__wall_motion_score")
            wmi = self._col(X_arr, "num__wall_motion_index")
            lvdd = self._col(X_arr, "num__lvdd")
            if wms is not None and wmi is not None:
                extra.append(wms + wmi)
            if fs is not None and lvdd is not None:
                extra.append(fs - lvdd)

        if not extra:
            return X_arr
        return np.column_stack([X_arr] + extra)


class CollinearAndArtifactPruner(BaseEstimator, TransformerMixin):
    """Train-fitted filter removing zero-variance, highly collinear, or missing-indicator columns."""

    def __init__(
        self,
        feature_names: list[str] | tuple[str, ...],
        corr_threshold: float = 0.94,
        drop_missing_indicators: bool = False,
    ) -> None:
        self.feature_names = feature_names
        self.corr_threshold = corr_threshold
        self.drop_missing_indicators = drop_missing_indicators

    def fit(self, X: Any, y: Any = None) -> "CollinearAndArtifactPruner":
        X_arr = np.asarray(X, dtype=float)
        n_cols = X_arr.shape[1]
        keep = np.ones(n_cols, dtype=bool)

        # 1. Drop near-zero variance columns on train
        stds = np.std(X_arr, axis=0)
        keep &= stds > 1e-7

        # 2. Optionally drop dataset-specific missingness indicators (e.g. for cross-hospital transfer)
        if self.drop_missing_indicators:
            for i, fname in enumerate(self.feature_names[:n_cols]):
                if "missingindicator" in fname or fname.endswith("_MISSING"):
                    keep[i] = False

        # 3. Greedy Pearson collinearity pruning on kept columns strictly from train
        if self.corr_threshold < 1.0 and int(keep.sum()) > 1:
            kept_idx = np.where(keep)[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                cmat = np.corrcoef(X_arr[:, kept_idx], rowvar=False)
            if cmat.ndim == 2:
                for pos_i in range(len(kept_idx)):
                    gi = kept_idx[pos_i]
                    if not keep[gi]:
                        continue
                    for pos_j in range(pos_i + 1, len(kept_idx)):
                        gj = kept_idx[pos_j]
                        if keep[gj] and np.isfinite(cmat[pos_i, pos_j]) and abs(cmat[pos_i, pos_j]) >= self.corr_threshold:
                            keep[gj] = False

        if int(keep.sum()) == 0:
            keep[:] = True
        self.keep_mask_ = keep
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if self.keep_mask_ is None:
            return X_arr
        return X_arr[:, self.keep_mask_]
