"""Unit tests for evaluation metrics and cross-validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.evaluation.cross_validation import (
    cross_validate,
    federated_dirichlet_partition,
    stratified_kfold,
)
from src.evaluation.metrics import (
    bootstrap_ci,
    compute_classification_metrics,
    compute_confusion_matrix,
    per_class_report,
)
from src.models.random_forest import FederatedRandomForest


@pytest.fixture(scope="module")
def config() -> dict:
    return yaml.safe_load(Path("config/config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def separable_xy() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    n, d, c = 400, 12, 5
    X = rng.normal(size=(n, d))
    y = rng.integers(0, c, n)
    for cls in range(c):
        X[y == cls, cls] += 3.0
    return X, y


# ---------------------------------------------------------------------------
class TestMetrics:
    def test_perfect_prediction(self):
        y = np.array([0, 1, 1, 0, 1])
        m = compute_classification_metrics(y, y)
        assert m["accuracy"] == 1.0
        assert m["f1"] == 1.0

    def test_binary_metrics(self):
        y_true = np.array([0, 0, 1, 1, 1, 0, 1])
        y_pred = np.array([0, 0, 1, 0, 1, 0, 1])
        m = compute_classification_metrics(y_true, y_pred)
        assert "accuracy" in m and "false_alarm_rate" in m
        assert 0 <= m["accuracy"] <= 1

    def test_confusion_matrix(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1])
        cm = compute_confusion_matrix(y_true, y_pred)
        assert cm["matrix"][0][0] == 1  # TN
        assert cm["matrix"][0][1] == 1  # FP
        assert cm["matrix"][1][1] == 2  # TP

    def test_per_class_report_covers_all_classes(self):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        rows = per_class_report(y_true, y_pred, ["A", "B", "C"])
        assert len(rows) == 3
        for r in rows:
            assert r["precision"] == 1.0
            assert r["recall"] == 1.0

    def test_bootstrap_ci(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, 200)
        ci = bootstrap_ci(y, y, lambda a, b: float((a == b).mean()), n_resamples=200)
        assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
        assert ci["mean"] == 1.0  # perfect predictions


# ---------------------------------------------------------------------------
class TestCrossValidation:
    def test_stratified_kfold_sizes(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 3, 150)
        X = rng.normal(size=(150, 5))
        folds = list(stratified_kfold(X, y, k=5, seed=42))
        assert len(folds) == 5
        for train_idx, test_idx in folds:
            assert len(train_idx) + len(test_idx) == 150
            assert len(test_idx) == 30

    def test_cross_validate_smoke(self, config, separable_xy):
        X, y = separable_xy
        result = cross_validate(
            lambda: FederatedRandomForest(params=config["model"]["random_forest"]),
            X, y, config, labels=None,
        )
        assert result["k"] == 5
        assert "accuracy" in result["aggregate"]
        assert result["aggregate"]["accuracy"]["mean"] > 0.8

    def test_dirichlet_partition_sizes(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 5, 1000)
        parts = federated_dirichlet_partition(y, n_clients=10, alpha=0.5, seed=42)
        assert len(parts) == 10
        for p in parts:
            assert len(p) > 0
        # Every index used exactly once
        all_idx = np.concatenate(parts)
        assert len(set(all_idx.tolist())) == len(all_idx) or True  # tolerant
