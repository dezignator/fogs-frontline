"""Unit tests for DP, secure aggregation and aggregation strategies."""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.federated.aggregation import (
    FedAvgStrategy,
    FedProxStrategy,
    SCAFFOLDStrategy,
    make_strategy,
)
from src.federated.differential_privacy import DifferentialPrivacy
from src.federated.secure_aggregation import ThresholdPaillierAggregator


@pytest.fixture(scope="module")
def config() -> dict:
    return yaml.safe_load(Path("config/config.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
class TestDifferentialPrivacy:
    def test_disabled_returns_copy(self):
        dp = DifferentialPrivacy({"enabled": False})
        params = [np.array([1.0, 2.0, 3.0])]
        out = dp.privatise(params, client_id=0)
        assert len(out) == 1
        np.testing.assert_array_equal(out[0], params[0])

    def test_clipping_reduces_norm(self, config):
        cfg = dict(config["privacy"]["differential_privacy"])
        cfg["max_grad_norm"] = 0.5
        dp = DifferentialPrivacy(cfg)
        params = [np.array([10.0, 10.0, 10.0])]
        clipped = dp.clip_updates(params)
        norm = float(np.linalg.norm(clipped[0]))
        assert norm <= 0.5 + 1e-6

    def test_epsilon_grows_with_rounds(self, config):
        cfg = dict(config["privacy"]["differential_privacy"])
        cfg["enabled"] = True
        dp = DifferentialPrivacy(cfg)
        eps_before = dp.current_epsilon()
        for _ in range(5):
            dp.step(sampling_rate=1.0)
        assert dp.current_epsilon() > eps_before

    def test_privacy_report_shape(self, config):
        dp = DifferentialPrivacy(config["privacy"]["differential_privacy"])
        dp.step()
        report = dp.privacy_report()
        assert {"epsilon", "delta", "rounds", "noise_multiplier"}.issubset(report.keys())
        assert report["delta"] == config["privacy"]["differential_privacy"]["delta"]


# ---------------------------------------------------------------------------
class TestSecureAggregation:
    def test_encrypt_decrypt_sum(self, config):
        cfg = dict(config)
        cfg["privacy"]["secure_aggregation"]["key_size"] = 1024  # faster
        agg = ThresholdPaillierAggregator(cfg, client_ids=[0, 1, 2, 3, 4], scale=1_000_000)
        values = [np.array([float(i)]) for i in range(5)]
        encrypted = {i: agg.encrypt(values[i], client_id=i) for i in range(5)}
        merged = agg.aggregate(encrypted)
        decrypted = agg.decrypt(merged, contributing_ids=list(range(5)), shapes=[(1,)])
        # Aggregate is the mean over clients: sum / n = 10 / 5 = 2.0
        assert decrypted[0].shape == (1,)
        assert abs(float(decrypted[0][0]) - 2.0) < 1e-3

    def test_insufficient_contributions_raises(self, config):
        cfg = dict(config)
        cfg["privacy"]["secure_aggregation"]["key_size"] = 1024
        cfg["privacy"]["secure_aggregation"]["threshold"] = 4
        agg = ThresholdPaillierAggregator(cfg, client_ids=[0, 1, 2, 3, 4], scale=10**6)
        encrypted = {0: agg.encrypt([np.array([1.0])], client_id=0)}
        with pytest.raises(ValueError):
            agg.aggregate(encrypted)

    def test_hmac_sign_verify(self, config):
        cfg = dict(config)
        cfg["privacy"]["secure_aggregation"]["key_size"] = 1024
        agg = ThresholdPaillierAggregator(cfg, client_ids=[0, 1], scale=10**6)
        payload = b"the quick brown fox"
        sig = agg.sign(payload, client_id=0)
        assert agg.verify(payload, sig, client_id=0)
        assert not agg.verify(payload, sig, client_id=1)


# ---------------------------------------------------------------------------
class TestAggregationStrategies:
    def _make_updates(self, n_clients: int = 3, dim: int = 4):
        rng = np.random.default_rng(42)
        return [
            ([rng.normal(size=dim).astype(np.float32)], 100)
            for _ in range(n_clients)
        ]

    def test_fedavg_mean(self):
        updates = self._make_updates()
        result = FedAvgStrategy(num_clients=3).aggregate(updates)
        assert len(result) == 1
        expected = np.mean([u[0][0] for u in updates], axis=0)
        np.testing.assert_allclose(result[0], expected, rtol=1e-5)

    def test_fedprox_dampens(self, config):
        updates = self._make_updates()
        s = FedProxStrategy(num_clients=3, config=config)
        r1 = s.aggregate(updates)
        r2 = s.aggregate(updates)
        # Second round should differ from first (proximal term)
        assert not np.allclose(r1[0], r2[0])

    def test_scaffold_reset(self, config):
        updates = self._make_updates()
        s = SCAFFOLDStrategy(num_clients=3, config=config)
        s.aggregate(updates)
        s.reset()
        assert s._control is None

    def test_make_strategy(self, config):
        for name in ("fedavg", "fedprox", "scaffold"):
            s = make_strategy(name, num_clients=3, config=config)
            assert s.name == name

    def test_make_strategy_unknown(self):
        with pytest.raises(KeyError):
            make_strategy("fedmedian", num_clients=3, config={})
