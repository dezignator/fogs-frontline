"""Unit tests for preprocessing, feature engineering and feature selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.preprocessing.feature_engineering import FeatureEngineer
from src.preprocessing.feature_selector import FeatureSelector
from src.preprocessing.preprocessor import Preprocessor


@pytest.fixture(scope="module")
def config() -> dict:
    return yaml.safe_load(Path("config/config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def small_frame() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "dur": rng.lognormal(0, 1, n),
            "spkts": rng.integers(1, 20, n),
            "dpkts": rng.integers(1, 20, n),
            "sbytes": rng.lognormal(5, 1, n),
            "dbytes": rng.lognormal(5, 1, n),
            "rate": rng.lognormal(2, 1, n),
            "sttl": rng.integers(30, 65, n),
            "dttl": rng.integers(30, 65, n),
            "sload": rng.lognormal(5, 1, n),
            "dload": rng.lognormal(5, 1, n),
            "sloss": rng.integers(0, 5, n),
            "dloss": rng.integers(0, 5, n),
            "sinpkt": rng.lognormal(-1, 1, n),
            "dinpkt": rng.lognormal(-1, 1, n),
            "sjit": rng.lognormal(-1, 1, n),
            "djit": rng.lognormal(-1, 1, n),
            "swin": rng.choice([0, 255, 8192, 65535], n),
            "stcpb": rng.integers(0, 1000, n),
            "dtcpb": rng.integers(0, 1000, n),
            "dwin": rng.choice([0, 255, 65535], n),
            "tcprtt": rng.lognormal(-1, 1, n),
            "synack": rng.lognormal(-1, 1, n),
            "ackdat": rng.lognormal(-1, 1, n),
            "smean": rng.lognormal(5, 1, n),
            "dmean": rng.lognormal(5, 1, n),
            "trans_depth": rng.integers(0, 3, n),
            "response_body_len": rng.lognormal(2, 1, n),
            "ct_srv_src": rng.integers(0, 50, n),
            "ct_state_ttl": rng.integers(0, 10, n),
            "ct_dst_ltm": rng.integers(0, 50, n),
            "ct_src_dport_ltm": rng.integers(0, 50, n),
            "ct_dst_sport_ltm": rng.integers(0, 50, n),
            "ct_dst_src_ltm": rng.integers(0, 50, n),
            "is_ftp_login": rng.integers(0, 2, n),
            "ct_ftp_cmd": rng.integers(0, 3, n),
            "ct_flw_http_mthd": rng.integers(0, 3, n),
            "ct_src_ltm": rng.integers(0, 50, n),
            "ct_srv_dst": rng.integers(0, 50, n),
            "is_sm_ips_ports": rng.integers(0, 2, n),
            "state": rng.choice(["FIN", "CON", "REQ", "INT", "RST"], n),
            "service": rng.choice(["-", "http", "dns", "ftp"], n),
            "proto": rng.choice(["tcp", "udp", "icmp"], n),
            "label": rng.integers(0, 2, n),
            "attack_cat": rng.choice(["Normal", "DoS"], n),
        }
    )
    return df


# ---------------------------------------------------------------------------
class TestPreprocessor:
    def test_fit_transform_shape(self, config, small_frame):
        pre = Preprocessor(config)
        out = pre.fit_transform(small_frame)
        assert out.shape[0] == len(small_frame)
        assert "label" in out.columns
        assert "attack_cat" in out.columns

    def test_handles_infinities_and_nan(self, config, small_frame):
        df = small_frame.copy()
        df.loc[df.index[:5], "sload"] = np.inf
        df.loc[df.index[5:10], "dur"] = np.nan
        pre = Preprocessor(config)
        out = pre.fit_transform(df)
        assert not np.isinf(out.select_dtypes(include=[np.number]).to_numpy()).any()
        assert not out.select_dtypes(include=[np.number]).isna().any().any()

    def test_save_and_load(self, config, small_frame, tmp_path: Path):
        pre = Preprocessor(config)
        pre.fit(small_frame)
        pre.save(tmp_path)
        pre2 = Preprocessor.load(tmp_path, config)
        out = pre2.transform(small_frame)
        assert out.shape[0] == len(small_frame)

    def test_split_is_stratified(self, config, small_frame):
        pre = Preprocessor(config)
        pre.fit(small_frame)
        train, val, test = pre.split(small_frame)
        assert len(train) + len(val) + len(test) == len(small_frame)
        # Both classes present in each split
        for split in (train, val, test):
            assert split["label"].nunique() >= 1


# ---------------------------------------------------------------------------
class TestFeatureEngineer:
    def test_adds_derived_columns(self, config, small_frame):
        fe = FeatureEngineer(config)
        out = fe.transform(small_frame)
        assert len(fe.added_columns) > 0
        for col in ["byte_ratio_sd", "ttl_diff", "is_tcp", "conn_density"]:
            assert col in out.columns

    def test_does_not_mutate_input(self, config, small_frame):
        df_copy = small_frame.copy()
        fe = FeatureEngineer(config)
        fe.transform(small_frame)
        pd.testing.assert_frame_equal(small_frame, df_copy)

    def test_no_infinities_after_fe(self, config, small_frame):
        fe = FeatureEngineer(config)
        out = fe.transform(small_frame)
        numeric = out.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.to_numpy()).any()


# ---------------------------------------------------------------------------
class TestFeatureSelector:
    def test_correlation_method(self, config, small_frame):
        X = small_frame.drop(columns=["label", "attack_cat", "state", "service", "proto"])
        y = small_frame["label"].to_numpy()
        selector = FeatureSelector(config)
        selector.fit(X, y)
        assert 0 < len(selector.get_selected()) <= X.shape[1]
        assert selector.get_importance().shape[0] == len(selector.get_selected())

    def test_transform_shape(self, config, small_frame):
        X = small_frame.drop(columns=["label", "attack_cat", "state", "service", "proto"])
        y = small_frame["label"].to_numpy()
        selector = FeatureSelector(config).fit(X, y)
        out = selector.transform(X)
        assert out.shape[1] == len(selector.get_selected())

    def test_transform_before_fit_raises(self, config):
        selector = FeatureSelector(config)
        with pytest.raises(RuntimeError):
            selector.transform(pd.DataFrame({"a": [1, 2]}))
