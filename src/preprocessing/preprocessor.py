"""
FOGS-FRONTLINE — data cleaning, encoding, scaling and split utilities.

The preprocessor is deliberately stateful so it can be *fitted* on the
training split and *applied* identically to validation, test and live
traffic. This mirrors the manuscript's preprocessing strategy:

    1.  Drop non-feature columns (``id``, ``attack_cat`` for the binary task).
    2.  Replace ±inf with NaN.
    3.  Impute missing values (median for numeric, mode for categorical).
    4.  Clip numerical outliers at mean ± 5σ.
    5.  One-hot encode categorical columns with ``handle_unknown='ignore'``.
    6.  Standardise numerical features (zero mean, unit variance).
    7.  Persist scaler, encoder and manifest to disk for reproducibility.

Public API
----------
``Preprocessor(config)``
    Instantiate from a loaded ``config.yaml`` mapping.
``fit(df)``                  → self
``transform(df)``            → DataFrame
``fit_transform(df)``        → DataFrame
``split(df)``                → (train, val, test)
``save(dir)`` / ``load(dir)``
``Preprocessor.verify_dataset_integrity(path)``  (static)
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LOGGER = logging.getLogger("fogs.preprocessing")

# ---------------------------------------------------------------------------
# Helper dataclass for the fitted state so we can pickle it atomically
# ---------------------------------------------------------------------------
@dataclass
class _FittedState:
    scaler: StandardScaler
    encoder: OneHotEncoder
    numeric_columns: list[str]
    categorical_columns: list[str]
    imputation_medians: dict[str, float] = field(default_factory=dict)
    imputation_modes: dict[str, Any] = field(default_factory=dict)
    feature_names_out: list[str] = field(default_factory=list)
    is_fitted: bool = False


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
class Preprocessor:
    """Stateful, config-driven preprocessing pipeline."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config
        data_cfg = config.get("data", {})
        pre_cfg = data_cfg.get("preprocessing", {})

        self.target_col: str = data_cfg.get("target_column", "label")
        self.attack_cat_col: str = data_cfg.get("attack_category_column", "attack_cat")
        self.numeric_columns: list[str] = list(data_cfg.get("numerical_columns", []))
        self.categorical_columns: list[str] = list(
            data_cfg.get("categorical_columns", [])
        )
        # Features used by the model — we keep the union minus labels
        self.feature_columns: list[str] = [
            c for c in data_cfg.get("feature_columns", [])
            if c not in {self.target_col, self.attack_cat_col}
        ]

        self.missing_strategy: str = pre_cfg.get("missing_value_strategy", "median")
        self.normalization: str = pre_cfg.get("normalization", "standard")
        self.encoding: str = pre_cfg.get("categorical_encoding", "onehot")
        self.handle_infinite: bool = pre_cfg.get("handle_infinite", True)
        self.clip_outliers: bool = pre_cfg.get("clip_outliers", True)
        self.outlier_std: float = float(pre_cfg.get("outlier_std_threshold", 5.0))

        self.state: _FittedState | None = None

    # -- Public API ---------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> Preprocessor:
        LOGGER.info("Fitting preprocessor on %d rows × %d columns", *df.shape)
        work = self._prepare(df, fitting=True)

        numeric = work[self.numeric_columns].to_numpy(dtype=np.float64)
        scaler = StandardScaler().fit(numeric)

        encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float64
        )
        encoder.fit(work[self.categorical_columns].astype(str))

        medians = work[self.numeric_columns].median(numeric_only=True).to_dict()
        modes = {
            c: work[c].astype(str).mode(dropna=True).iloc[0]
            if not work[c].mode(dropna=True).empty else "-"
            for c in self.categorical_columns
        }

        feature_names_out = list(self.numeric_columns) + list(
            encoder.get_feature_names_out(self.categorical_columns)
        )

        self.state = _FittedState(
            scaler=scaler,
            encoder=encoder,
            numeric_columns=list(self.numeric_columns),
            categorical_columns=list(self.categorical_columns),
            imputation_medians={k: float(v) for k, v in medians.items()},
            imputation_modes=modes,
            feature_names_out=feature_names_out,
            is_fitted=True,
        )
        LOGGER.info(
            "Preprocessor fitted: %d numeric + %d categorical → %d output features",
            len(self.numeric_columns),
            len(self.categorical_columns),
            len(feature_names_out),
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.state is None or not self.state.is_fitted:
            raise RuntimeError("Preprocessor.transform called before fit().")

        work = self._prepare(df, fitting=False)
        numeric = work[self.state.numeric_columns].to_numpy(dtype=np.float64)
        scaled = self.state.scaler.transform(numeric)

        encoded = self.state.encoder.transform(
            work[self.state.categorical_columns].astype(str)
        )

        out = np.hstack([scaled, encoded])
        out_df = pd.DataFrame(out, columns=self.state.feature_names_out, index=df.index)

        # Carry labels through if present
        if self.target_col in df.columns:
            out_df[self.target_col] = df[self.target_col].values
        if self.attack_cat_col in df.columns:
            out_df[self.attack_cat_col] = df[self.attack_cat_col].astype(str).values
        return out_df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def split(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Stratified train / val / test split using config ratios."""
        dcfg = self.config.get("data", {})
        test_size = float(dcfg.get("test_size", 0.20))
        val_size = float(dcfg.get("val_size", 0.10))
        seed = int(dcfg.get("random_state", 42))

        strat = df[self.target_col] if dcfg.get("stratify", True) else None
        train, temp = train_test_split(
            df, test_size=test_size + val_size, random_state=seed, stratify=strat
        )
        strat2 = temp[self.target_col] if dcfg.get("stratify", True) else None
        relative_val = val_size / (test_size + val_size)
        val, test = train_test_split(
            temp, test_size=relative_val, random_state=seed, stratify=strat2
        )
        LOGGER.info("Split → train=%d val=%d test=%d", len(train), len(val), len(test))
        return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

    # -- Persistence --------------------------------------------------------
    def save(self, out_dir: Path | str = "data/processed") -> Path:
        if self.state is None:
            raise RuntimeError("Cannot save an unfitted Preprocessor.")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "preprocessor.pkl").open("wb") as fh:
            pickle.dump(self.state, fh, protocol=pickle.HIGHEST_PROTOCOL)
        (out / "feature_columns.json").write_text(
            json.dumps(
                {
                    "feature_columns_out": self.state.feature_names_out,
                    "numeric_columns": self.state.numeric_columns,
                    "categorical_columns": self.state.categorical_columns,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        LOGGER.info("Preprocessor saved to %s", out)
        return out

    @classmethod
    def load(cls, in_dir: Path | str, config: Mapping[str, Any]) -> Preprocessor:
        obj = cls(config)
        inp = Path(in_dir) / "preprocessor.pkl"
        with inp.open("rb") as fh:
            obj.state = pickle.load(fh)
        LOGGER.info("Preprocessor loaded from %s", in_dir)
        return obj

    # -- Integrity check ----------------------------------------------------
    @staticmethod
    def verify_dataset_integrity(path: Path | str) -> bool:
        """Assert that train/val/test parquet files are present and sane."""
        p = Path(path)
        required = ["train.parquet", "val.parquet", "test.parquet"]
        all_ok = True
        for name in required:
            f = p / name
            if not f.exists():
                LOGGER.error("[MISS] %s", f)
                all_ok = False
                continue
            df = pd.read_parquet(f)
            if df.isna().any().any():
                LOGGER.error("[NaN] %s contains missing values", f)
                all_ok = False
            if df.duplicated().any():
                LOGGER.error("[DUP] %s contains duplicate rows", f)
                all_ok = False
            LOGGER.info("[OK] %s : %d rows × %d features", f.name, *df.shape)
        return all_ok

    # -- Internals ----------------------------------------------------------
    def _prepare(self, df: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        work = df.copy()

        # 1. only keep configured feature columns
        keep = [c for c in self.feature_columns if c in work.columns]
        work = work[keep]

        # 2. infinities → NaN
        if self.handle_infinite:
            work[self.numeric_columns] = work[self.numeric_columns].replace(
                [np.inf, -np.inf], np.nan
            )

        # 3. numeric imputation
        for col in self.numeric_columns:
            if col not in work.columns:
                continue
            if fitting:
                fill = work[col].median()
                if pd.isna(fill):
                    fill = 0.0
            else:
                fill = self.state.imputation_medians.get(col, 0.0) if self.state else 0.0
            work[col] = work[col].fillna(fill).astype(np.float64)

        # 4. outlier clipping
        if self.clip_outliers:
            for col in self.numeric_columns:
                if col not in work.columns:
                    continue
                mu = work[col].mean()
                sigma = work[col].std(ddof=0) or 1.0
                lo, hi = mu - self.outlier_std * sigma, mu + self.outlier_std * sigma
                work[col] = work[col].clip(lo, hi)

        # 5. categorical imputation
        for col in self.categorical_columns:
            if col not in work.columns:
                continue
            if fitting:
                mode = work[col].mode(dropna=True)
                fill = mode.iloc[0] if not mode.empty else "-"
            else:
                fill = self.state.imputation_modes.get(col, "-") if self.state else "-"
            work[col] = work[col].fillna(fill).astype(str)

        return work
