"""
FOGS-FRONTLINE — domain-driven feature engineering.

Raw UNSW-NB15 features encode low-level packet counters. Domain knowledge
tells us that a large number of *derived* features carry additional signal
about attack behaviour — ratios, per-packet statistics, TTL asymmetries and
burstiness. This module adds them deterministically so the final model can
leverage the additional expressiveness. Every derived feature is documented
with the physical interpretation used in the manuscript's feature-importance
figure.

Derived feature groups
----------------------
* flow_ratios        → sbytes/dbytes, spkts/dpkts, rate/load
* packet_stats       → mean packet size, size variance proxy
* ttl_features       → TTL asymmetry, TTL bucket
* connection_scores  → connection-density scores
* burstiness         → jitter per packet, jitter asymmetry
* protocol_flags     → is_tcp / is_udp / is_icmp
* temporal           → duration bucket, load-per-second
"""

from __future__ import annotations

import logging
from typing import Mapping, Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("fogs.feature_engineering")

_SAFE_DIV = 1e-9


class FeatureEngineer:
    """Add domain-knowledge features to a UNSW-NB15-like DataFrame."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = config or {}
        self.added_columns: list[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        start_cols = set(work.columns)

        work = self._flow_ratios(work)
        work = self._packet_stats(work)
        work = self._ttl_features(work)
        work = self._connection_scores(work)
        work = self._burstiness(work)
        work = self._protocol_flags(work)
        work = self._temporal(work)

        self.added_columns = sorted(set(work.columns) - start_cols)
        LOGGER.info(
            "FeatureEngineer added %d derived features: %s",
            len(self.added_columns),
            ", ".join(self.added_columns[:6]) + (" ..." if len(self.added_columns) > 6 else ""),
        )
        return work

    # ------------------------------------------------------------------
    # Feature groups
    # ------------------------------------------------------------------
    def _flow_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        df["byte_ratio_sd"] = df["sbytes"] / (df["dbytes"] + _SAFE_DIV)
        df["packet_ratio_sd"] = df["spkts"] / (df["dpkts"] + _SAFE_DIV)
        df["load_ratio_sd"] = df["sload"] / (df["dload"] + _SAFE_DIV)
        df["loss_ratio_sd"] = df["sloss"] / (df["sbytes"] + _SAFE_DIV)
        df["loss_ratio_ds"] = df["dloss"] / (df["dbytes"] + _SAFE_DIV)
        df["rate_per_byte"] = df["rate"] / (df["sbytes"] + _SAFE_DIV)
        return df

    def _packet_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        df["mean_byte_per_spkt"] = df["sbytes"] / (df["spkts"] + _SAFE_DIV)
        df["mean_byte_per_dpkt"] = df["dbytes"] / (df["dpkts"] + _SAFE_DIV)
        df["mean_byte_per_pkt"] = (
            (df["sbytes"] + df["dbytes"]) / (df["spkts"] + df["dpkts"] + _SAFE_DIV)
        )
        df["total_bytes"] = df["sbytes"] + df["dbytes"]
        df["total_pkts"] = df["spkts"] + df["dpkts"]
        df["total_loss"] = df["sloss"] + df["dloss"]
        return df

    def _ttl_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["ttl_diff"] = df["sttl"] - df["dttl"]
        df["ttl_abs_diff"] = df["ttl_diff"].abs()
        df["is_ttl_asymmetric"] = (df["ttl_abs_diff"] > 15).astype(np.int8)
        # bucket TTLs into common OS families
        df["sttl_bucket"] = pd.cut(
            df["sttl"], bins=[-1, 31, 63, 127, 255],
            labels=["low", "unix", "windows", "high"],
        ).astype(str)
        return df

    def _connection_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        df["conn_density"] = (
            df["ct_srv_src"] + df["ct_dst_src_ltm"] + df["ct_srv_dst"]
        ) / 3.0
        df["service_spread"] = df["ct_srv_src"] / (df["ct_srv_dst"] + _SAFE_DIV)
        df["port_scan_score"] = (
            df["ct_dst_sport_ltm"] + df["ct_src_dport_ltm"]
        ) / 2.0
        return df

    def _burstiness(self, df: pd.DataFrame) -> pd.DataFrame:
        df["jit_ratio"] = df["sjit"] / (df["djit"] + _SAFE_DIV)
        df["jit_per_pkt"] = (df["sjit"] + df["djit"]) / (df["total_pkts"] + _SAFE_DIV)
        df["interpkt_ratio"] = df["sinpkt"] / (df["dinpkt"] + _SAFE_DIV)
        df["rtt_per_pkt"] = df["tcprtt"] / (df["total_pkts"] + _SAFE_DIV)
        return df

    def _protocol_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        proto = df["proto"].astype(str).str.lower()
        df["is_tcp"] = (proto == "tcp").astype(np.int8)
        df["is_udp"] = (proto == "udp").astype(np.int8)
        df["is_icmp"] = (proto == "icmp").astype(np.int8)

        state = df["state"].astype(str)
        df["is_syn"] = state.str.contains("SYN", case=False, na=False).astype(np.int8)
        df["is_rst"] = state.str.contains("RST", case=False, na=False).astype(np.int8)
        df["is_fin"] = state.str.contains("FIN", case=False, na=False).astype(np.int8)
        return df

    def _temporal(self, df: pd.DataFrame) -> pd.DataFrame:
        df["log_dur"] = np.log1p(df["dur"])
        df["dur_bucket"] = pd.cut(
            df["dur"], bins=[-0.01, 0.1, 1.0, 10.0, np.inf],
            labels=["tiny", "short", "medium", "long"],
        ).astype(str)
        df["load_per_sec"] = (df["sload"] + df["dload"]) / (df["dur"] + _SAFE_DIV)
        return df
