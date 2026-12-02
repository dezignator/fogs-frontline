"""
FOGS-FRONTLINE — UNSW-NB15 file-structure simulator.

For situations where the real corpus is unavailable *and* downstream code
expects the exact UNSW-NB15 CSV layout (``UNSW_NB15_training-set.csv`` and
``UNSW_NB15_testing-set.csv`` plus a feature metadata CSV), this module
produces that exact layout using the same generator as the toy dataset.

Downstream code (``Preprocessor``, ``FeatureSelector``, training scripts)
does not care that the CSVs are synthetic — only that they match the schema.

Public API
----------
``UNSWSimulator(config)``
``write(output_dir, n_train, n_test)``  → Path
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from src.data_generation.toy_dataset_generator import (
    ATTACK_FAMILIES,
    FEATURE_COLUMNS,
    ToyDatasetGenerator,
)

LOGGER = logging.getLogger("fogs.data_generation.unsw_sim")


# ---------------------------------------------------------------------------
class UNSWSimulator:
    def __init__(
        self,
        config: Mapping[str, Any],
        attack_config_path: Path | str = Path("config/attack_scenarios.yaml"),
    ) -> None:
        self.config = config
        self.attack_config_path = Path(attack_config_path)
        self.seed = int(config.get("experiment", {}).get("seed", 42))

    # ------------------------------------------------------------------
    def write(
        self,
        output_dir: Path | str = "data/raw/UNSW-NB15",
        n_train: int = 175_341,
        n_test: int = 82_332,
    ) -> Path:
        """Write UNSW-NB15-compatible CSVs to ``output_dir``."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        gen = ToyDatasetGenerator(
            config_path=self.attack_config_path, seed=self.seed
        )

        LOGGER.info("Generating %d training records", n_train)
        train_splits = gen.generate(n_records=n_train + 5_000)
        train_df = pd.concat([train_splits["train"], train_splits["val"]], ignore_index=True)
        train_df = train_df.iloc[:n_train].reset_index(drop=True)

        LOGGER.info("Generating %d testing records", n_test)
        test_splits = gen.generate(n_records=n_test + 20_000)
        test_df = pd.concat(
            [test_splits["train"], test_splits["val"], test_splits["test"]],
            ignore_index=True,
        )
        test_df = test_df.iloc[:n_test].reset_index(drop=True)

        # Reindex to the exact UNSW-NB15 column order
        cols = list(FEATURE_COLUMNS) + ["label", "attack_cat"]
        train_df = train_df[[c for c in cols if c in train_df.columns]]
        test_df = test_df[[c for c in cols if c in test_df.columns]]

        train_path = out / "UNSW_NB15_training-set.csv"
        test_path = out / "UNSW_NB15_testing-set.csv"
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        self._write_features_csv(out / "NUSW-NB15_features.csv")
        self._write_ground_truth(test_df, out / "NUSW-NB15_GT.csv")

        LOGGER.info(
            "UNSW-NB15 simulated corpus written to %s\n  training: %d rows\n  testing : %d rows",
            out, len(train_df), len(test_df),
        )
        return out

    # ------------------------------------------------------------------
    def _write_features_csv(self, path: Path) -> None:
        # 1-indexed feature metadata matching the real file format
        rows = []
        for i, feature in enumerate(FEATURE_COLUMNS, start=1):
            dtype = self._infer_type(feature)
            rows.append({"No": i, "Name": feature, "Type": dtype})
        rows.append({"No": len(rows) + 1, "Name": "label", "Type": "Integer"})
        rows.append({"No": len(rows) + 1, "Name": "attack_cat", "Type": "Nominal"})
        pd.DataFrame(rows).to_csv(path, index=False)
        LOGGER.debug("Wrote %s", path)

    def _write_ground_truth(self, test_df: pd.DataFrame, path: Path) -> None:
        gt = test_df[["id", "attack_cat", "label"]].copy()
        gt["attack_cat"] = gt["attack_cat"].astype(str)
        gt.to_csv(path, index=False)
        LOGGER.debug("Wrote %s", path)

    @staticmethod
    def _infer_type(feature: str) -> str:
        categorical = {"state", "service", "proto"}
        if feature in categorical:
            return "Nominal"
        if feature in {"is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd",
                       "is_sm_ips_ports", "spkts", "dpkts", "sttl", "dttl",
                       "swin", "dwin", "trans_depth", "ct_srv_src",
                       "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
                       "ct_dst_sport_ltm", "ct_dst_src_ltm", "ct_src_ltm",
                       "ct_srv_dst", "sloss", "dloss"}:
            return "Integer"
        return "Float"


# ---------------------------------------------------------------------------
def write_unsw_simulated(
    config: Mapping[str, Any],
    output_dir: Path | str = "data/raw/UNSW-NB15",
    n_train: int = 175_341,
    n_test: int = 82_332,
) -> Path:
    sim = UNSWSimulator(config)
    return sim.write(output_dir=output_dir, n_train=n_train, n_test=n_test)
