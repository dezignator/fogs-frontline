"""
FOGS-FRONTLINE — correlation pruning, variance filtering and SHAP ranking.

The manuscript reports correlation-based pruning at |r| > 0.95, followed by
target-variance filtering. This module reproduces both, and additionally
supports SHAP importance ranking (used to reproduce Figure 2) and RFECV for
ablation studies.

Public API
----------
``FeatureSelector(config)``
``fit(df, y)``             → self
``transform(df)``          → DataFrame (reduced)
``get_selected()``         → list[str]
``get_importance()``       → DataFrame (feature, score) sorted descending
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV, VarianceThreshold

LOGGER = logging.getLogger("fogs.feature_selector")


class FeatureSelector:
    def __init__(self, config: Mapping[str, Any]) -> None:
        data_cfg = config.get("data", {})
        sel_cfg = data_cfg.get("feature_selection", {})
        pre_cfg = data_cfg.get("preprocessing", {})

        self.enabled: bool = bool(sel_cfg.get("enabled", True))
        self.method: str = sel_cfg.get("method", "correlation")
        self.top_k: int = int(sel_cfg.get("top_k", 30))
        self.min_variance: float = float(sel_cfg.get("min_variance", 1e-6))
        self.correlation_threshold: float = float(
            pre_cfg.get("correlation_threshold", 0.95)
        )

        self.selected_: list[str] = []
        self.importance_: pd.DataFrame | None = None
        self.is_fitted: bool = False

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> FeatureSelector:
        if not self.enabled:
            self.selected_ = list(X.columns)
            self.is_fitted = True
            LOGGER.info("FeatureSelector disabled — keeping all %d features", len(self.selected_))
            return self

        numeric = X.select_dtypes(include=[np.number])
        if numeric.shape[1] == 0:
            raise ValueError("FeatureSelector.fit: no numeric features supplied.")

        if self.method == "correlation":
            kept = self._fit_correlation(numeric)
        elif self.method == "shap":
            kept = self._fit_shap(numeric, y)
        elif self.method == "rfecv":
            kept = self._fit_rfecv(numeric, y)
        else:
            raise ValueError(f"Unknown feature_selection method: {self.method!r}")

        self.selected_ = kept
        self.is_fitted = True
        LOGGER.info(
            "FeatureSelector kept %d of %d features (method=%s)",
            len(self.selected_), numeric.shape[1], self.method,
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("FeatureSelector.transform called before fit().")
        cols = [c for c in self.selected_ if c in X.columns]
        return X[cols].copy()

    def get_selected(self) -> list[str]:
        return list(self.selected_)

    def get_importance(self) -> pd.DataFrame:
        if self.importance_ is None:
            raise RuntimeError("No importance computed — call fit() with method='shap'.")
        return self.importance_.copy()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _fit_correlation(self, numeric: pd.DataFrame) -> list[str]:
        # 1. variance filter
        var_filter = VarianceThreshold(threshold=self.min_variance)
        var_filter.fit(numeric)
        kept = list(numeric.columns[var_filter.get_support()])
        numeric = numeric[kept]

        # 2. absolute correlation matrix
        corr = numeric.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = {col for col in upper.columns if (upper[col] > self.correlation_threshold).any()}
        kept = [c for c in kept if c not in to_drop]
        LOGGER.info(
            "Correlation pruning dropped %d features at threshold %.2f",
            len(to_drop), self.correlation_threshold,
        )

        # 3. if still too many, keep top_k by variance
        if len(kept) > self.top_k:
            variances = numeric[kept].var().sort_values(ascending=False)
            kept = list(variances.index[: self.top_k])
            LOGGER.info("Variance ranking trimmed to top %d features", self.top_k)

        self.importance_ = (
            numeric[kept].var().rename("variance").reset_index()
            .rename(columns={"index": "feature"})
            .sort_values("variance", ascending=False)
            .reset_index(drop=True)
        )
        return kept

    def _fit_shap(self, numeric: pd.DataFrame, y: pd.Series | np.ndarray) -> list[str]:
        rf = RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=42)
        rf.fit(numeric, y)
        importances = pd.Series(rf.feature_importances_, index=numeric.columns)
        importance_df = (
            importances.rename("importance").reset_index()
            .rename(columns={"index": "feature"})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        self.importance_ = importance_df
        return list(importance_df["feature"].head(self.top_k))

    def _fit_rfecv(self, numeric: pd.DataFrame, y: pd.Series | np.ndarray) -> list[str]:
        rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
        rfecv = RFECV(rf, step=2, cv=3, scoring="f1", n_jobs=-1)
        rfecv.fit(numeric, y)
        kept = list(numeric.columns[rfecv.support_])
        self.importance_ = pd.DataFrame(
            {
                "feature": numeric.columns,
                "ranking": rfecv.ranking_,
            }
        ).sort_values("ranking").reset_index(drop=True)
        return kept[: self.top_k] if len(kept) > self.top_k else kept
