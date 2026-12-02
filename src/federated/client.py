"""
FOGS-FRONTLINE — Flower federated client.

Each client holds its *own* private data partition. It never transmits the
raw data; only the model parameters leave the client, after the configured
privacy layer (differential privacy, per-example gradient clipping) has been
applied.

Flower 1.9 interface: ``fl.client.NumPyClient`` with ``get_parameters``,
``fit``, ``evaluate``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

import flwr as fl
from flwr.common import Config, FitRes, NDArrays, Scalar

from src.federated.differential_privacy import DifferentialPrivacy
from src.models.model_factory import ModelFactory

LOGGER = logging.getLogger("fogs.federated.client")


@dataclass
class ClientStats:
    round_fit_times: list[float] = field(default_factory=list)
    round_eval_times: list[float] = field(default_factory=list)
    round_accuracies: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        return {
            "mean_fit_time_s": float(np.mean(self.round_fit_times)) if self.round_fit_times else 0.0,
            "mean_eval_time_s": float(np.mean(self.round_eval_times)) if self.round_eval_times else 0.0,
            "mean_accuracy": float(np.mean(self.round_accuracies)) if self.round_accuracies else 0.0,
        }


class IDSClient(fl.client.NumPyClient):
    """A single edge device participating in federated training."""

    def __init__(
        self,
        client_id: int,
        config: Mapping[str, Any],
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> None:
        super().__init__()
        self.client_id = client_id
        self.config = config
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test

        self.model = ModelFactory.create(config)
        self.dp = DifferentialPrivacy(config.get("privacy", {}).get("differential_privacy", {}))
        self.stats = ClientStats()

        fl_cfg = config.get("federated", {})
        self.local_epochs = int(fl_cfg.get("client_epochs", 5))
        self.batch_size = int(fl_cfg.get("batch_size", 64))

        # Local validation split (10 %) — used for reporting only, never sent
        rng = np.random.default_rng(int(config.get("experiment", {}).get("seed", 42)) + client_id)
        n = len(self.X_train)
        idx = rng.permutation(n)
        cut = int(0.9 * n)
        self.X_fit, self.y_fit = self.X_train[idx[:cut]], self.y_train[idx[:cut]]
        self.X_val, self.y_val = self.X_train[idx[cut:]], self.y_train[idx[cut:]]

        LOGGER.info(
            "Client %d initialised: fit=%d, val=%d, test=%d",
            client_id, len(self.X_fit), len(self.X_val), len(self.X_test),
        )

    # ------------------------------------------------------------------
    def get_parameters(self, config: Config) -> NDArrays:
        return self.model.get_parameters()

    def fit(self, parameters: NDArrays, config: Config) -> tuple[NDArrays, int, dict[str, Scalar]]:
        t0 = time.time()
        self.model.set_parameters(parameters)

        for _ in range(self.local_epochs):
            self.model.fit(self.X_fit, self.y_fit)

        # DP post-processing — clip and add Gaussian noise to updates
        updates = self.model.get_parameters()
        noised = self.dp.privatise(updates, client_id=self.client_id)

        metrics = self.model.evaluate(self.X_val, self.y_val)
        metrics.update({
            "client_id": self.client_id,
            "fit_duration_s": float(time.time() - t0),
            "dp_epsilon": float(self.dp.current_epsilon()),
        })
        self.stats.round_fit_times.append(time.time() - t0)
        self.stats.round_accuracies.append(metrics["accuracy"])

        LOGGER.info(
            "Client %d fit: acc=%.4f f1=%.4f ε=%.3f t=%.2fs",
            self.client_id,
            metrics["accuracy"],
            metrics["f1"],
            metrics["dp_epsilon"],
            metrics["fit_duration_s"],
        )
        return noised, len(self.X_fit), metrics

    def evaluate(self, parameters: NDArrays, config: Config) -> tuple[float, int, dict[str, Scalar]]:
        t0 = time.time()
        self.model.set_parameters(parameters)
        metrics = self.model.evaluate(self.X_test, self.y_test)
        loss = 1.0 - metrics["accuracy"]
        metrics.update({
            "client_id": self.client_id,
            "eval_duration_s": float(time.time() - t0),
        })
        self.stats.round_eval_times.append(time.time() - t0)
        LOGGER.info(
            "Client %d eval: acc=%.4f f1=%.4f t=%.2fs",
            self.client_id, metrics["accuracy"], metrics["f1"], metrics["eval_duration_s"],
        )
        return float(loss), len(self.X_test), metrics

    # ------------------------------------------------------------------
    @classmethod
    def from_partition(
        cls,
        client_id: int,
        config: Mapping[str, Any],
        partition: dict[str, np.ndarray],
    ) -> IDSClient:
        return cls(
            client_id=client_id,
            config=config,
            X_train=partition["X_train"],
            y_train=partition["y_train"],
            X_test=partition["X_test"],
            y_test=partition["y_test"],
        )
