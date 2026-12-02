"""Unit tests for Random Forest, MLP and the model factory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.models.model_factory import ModelFactory
from src.models.neural_network import IDSMLP
from src.models.random_forest import FederatedRandomForest


@pytest.fixture(scope="module")
def config() -> dict:
    return yaml.safe_load(Path("config/config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def small_xy() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    n, d, c = 300, 20, 10
    X = rng.normal(size=(n, d))
    y = rng.integers(0, c, n)
    # make the problem separable
    for cls in range(c):
        mask = y == cls
        X[mask, cls] += 3.0
    return X, y


# ---------------------------------------------------------------------------
class TestFederatedRandomForest:
    def test_fit_predict(self, config, small_xy):
        X, y = small_xy
        rf = FederatedRandomForest(params=config["model"]["random_forest"])
        rf.fit(X, y)
        preds = rf.predict(X)
        assert preds.shape == y.shape
        assert rf.score(X, y) > 0.9

    def test_evaluate_returns_metrics(self, config, small_xy):
        X, y = small_xy
        rf = FederatedRandomForest(params=config["model"]["random_forest"])
        rf.fit(X, y)
        m = rf.evaluate(X, y)
        assert set(m.keys()) == {"accuracy", "precision", "recall", "f1"}
        assert m["accuracy"] > 0.9

    def test_get_set_parameters_round_trip(self, config, small_xy):
        X, y = small_xy
        rf = FederatedRandomForest(params=config["model"]["random_forest"])
        rf.fit(X, y)
        params = rf.get_parameters()
        assert len(params) == 2  # header + blob

        rf2 = FederatedRandomForest(params=config["model"]["random_forest"])
        rf2.n_features_in_ = X.shape[1]
        rf2.classes_ = np.unique(y)
        rf2.set_parameters(params)
        assert rf2.is_fitted

    def test_save_load(self, config, small_xy, tmp_path: Path):
        X, y = small_xy
        rf = FederatedRandomForest(params=config["model"]["random_forest"])
        rf.fit(X, y)
        path = tmp_path / "rf.pkl"
        rf.save(path)
        rf2 = FederatedRandomForest.load(path, params=config["model"]["random_forest"])
        assert rf2.is_fitted
        assert rf2.score(X, y) > 0.9


# ---------------------------------------------------------------------------
class TestIDSMLP:
    def test_fit_predict(self, config, small_xy):
        X, y = small_xy
        params = dict(config["model"]["mlp"])
        params["epochs"] = 3
        mlp = IDSMLP(params=params, n_classes=10, device="cpu")
        mlp.fit(X, y)
        preds = mlp.predict(X)
        assert preds.shape == y.shape
        assert mlp.evaluate(X, y)["accuracy"] > 0.5

    def test_get_set_parameters(self, config, small_xy):
        X, y = small_xy
        params = dict(config["model"]["mlp"])
        params["epochs"] = 2
        mlp = IDSMLP(params=params, n_classes=10, device="cpu")
        mlp.fit(X, y)
        weights = mlp.get_parameters()
        assert len(weights) > 0

        mlp2 = IDSMLP(params=params, n_classes=10, device="cpu")
        mlp2.input_dim = X.shape[1]
        mlp2.set_parameters(weights)
        # Predictions should match exactly
        assert np.allclose(mlp.predict(X), mlp2.predict(X))


# ---------------------------------------------------------------------------
class TestModelFactory:
    def test_create_rf(self, config):
        m = ModelFactory.create(config, name="random_forest")
        assert isinstance(m, FederatedRandomForest)

    def test_create_mlp(self, config):
        m = ModelFactory.create(config, name="mlp")
        assert isinstance(m, IDSMLP)

    def test_unknown_model_raises(self, config):
        with pytest.raises(KeyError):
            ModelFactory.create(config, name="transformer")

    def test_available(self):
        assert "random_forest" in ModelFactory.available()
        assert "mlp" in ModelFactory.available()
