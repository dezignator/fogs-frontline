"""
FOGS-FRONTLINE — federated aggregator with DP-aware FedAvg.

Runs the central aggregation loop:

  * custom FedAvg strategy
  * per-round convergence tracking and early stopping
  * distributed-simulation helper (no separate gRPC processes required)

Public API
----------
``IDSServer(config)``
``run_simulation(partitions, client_factory)`` → history dict
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from src.federated.differential_privacy import DifferentialPrivacy

LOGGER = logging.getLogger("fogs.federated.server")


@dataclass
class RoundMetrics:
    round: int
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    epsilon: float
    duration_s: float


@dataclass
class TrainingHistory:
    rounds: list[RoundMetrics] = field(default_factory=list)
    converged_at: int | None = None

    def append(self, m: RoundMetrics) -> None:
        self.rounds.append(m)

    def last(self) -> RoundMetrics | None:
        return self.rounds[-1] if self.rounds else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": [m.__dict__ for m in self.rounds],
            "converged_at": self.converged_at,
        }


class FedAvgAggregator:
    """Weighted average of client parameter vectors."""

    @staticmethod
    def aggregate(
        updates: Sequence[tuple[list[np.ndarray], int]],
    ) -> list[np.ndarray]:
        total = sum(n for _, n in updates)
        if total == 0:
            raise ValueError("No examples across clients — cannot aggregate.")
        n_arrays = len(updates[0][0])
        out: list[np.ndarray] = []
        for i in range(n_arrays):
            acc = np.zeros_like(updates[0][0][i], dtype=np.float64)
            for params, n in updates:
                acc += params[i].astype(np.float64) * n
            out.append((acc / total).astype(updates[0][0][i].dtype))
        return out


class IDSServer:
    """Top-level federated training controller."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config
        fl_cfg = config.get("federated", {})
        self.num_rounds = int(fl_cfg.get("num_rounds", 50))
        self.num_clients = int(fl_cfg.get("num_clients", 20))
        self.fraction_fit = float(fl_cfg.get("fraction_fit", 1.0))
        self.convergence_threshold = float(fl_cfg.get("convergence_threshold", 1e-4))
        self.patience = int(fl_cfg.get("patience", 5))
        self.seed = int(config.get("experiment", {}).get("seed", 42))

        priv_cfg = config.get("privacy", {}).get("differential_privacy", {})
        self.dp = DifferentialPrivacy(priv_cfg)
        self.aggregator = FedAvgAggregator()
        self.history = TrainingHistory()

    # ------------------------------------------------------------------
    def run_simulation(
        self,
        partitions: list[dict[str, np.ndarray]],
        client_factory: Callable[[int, dict[str, np.ndarray]], Any],
    ) -> TrainingHistory:
        """In-process federated simulation (no gRPC)."""
        if len(partitions) < self.num_clients:
            raise ValueError(
                f"Need ≥ {self.num_clients} partitions; got {len(partitions)}."
            )
        rng = np.random.default_rng(self.seed)

        clients = [
            client_factory(i, partitions[i])
            for i in range(self.num_clients)
        ]
        global_params = clients[0].get_parameters(config={})

        best_loss = float("inf")
        rounds_since_improvement = 0
        t_start = time.time()

        for rnd in range(1, self.num_rounds + 1):
            t0 = time.time()

            # client sampling
            n_selected = max(
                int(round(self.fraction_fit * self.num_clients)), 1
            )
            selected = rng.choice(self.num_clients, size=n_selected, replace=False)

            updates: list[tuple[list[np.ndarray], int]] = []
            client_metrics = []
            for idx in selected:
                client = clients[int(idx)]
                params, n_examples, metrics = client.fit(global_params, config={"round": rnd})
                updates.append((params, n_examples))
                client_metrics.append(metrics)

            # aggregate
            global_params = self.aggregator.aggregate(updates)

            # central DP accounting
            self.dp.step()

            # evaluate a sample of clients against the global model
            evals = []
            for idx in selected[: min(5, len(selected))]:
                loss, n_eval, metrics = clients[int(idx)].evaluate(
                    global_params, config={"round": rnd}
                )
                evals.append((loss, metrics))

            mean_loss = float(np.mean([e[0] for e in evals]))
            mean_metrics = {
                k: float(np.mean([e[1].get(k, 0.0) for e in evals]))
                for k in ("accuracy", "precision", "recall", "f1")
            }

            rm = RoundMetrics(
                round=rnd,
                loss=mean_loss,
                accuracy=mean_metrics["accuracy"],
                precision=mean_metrics["precision"],
                recall=mean_metrics["recall"],
                f1=mean_metrics["f1"],
                epsilon=float(self.dp.current_epsilon()),
                duration_s=float(time.time() - t0),
            )
            self.history.append(rm)

            LOGGER.info(
                "Round %02d/%02d loss=%.4f acc=%.4f f1=%.4f ε=%.3f t=%.2fs",
                rnd, self.num_rounds, rm.loss, rm.accuracy, rm.f1,
                rm.epsilon, rm.duration_s,
            )

            # convergence check
            if best_loss - mean_loss < self.convergence_threshold:
                rounds_since_improvement += 1
            else:
                rounds_since_improvement = 0
                best_loss = mean_loss

            if rounds_since_improvement >= self.patience:
                self.history.converged_at = rnd
                LOGGER.info("Converged at round %d (patience=%d)", rnd, self.patience)
                break

        total = time.time() - t_start
        LOGGER.info(
            "Federated training finished: %d rounds, %.1fs, final acc=%.4f",
            len(self.history.rounds),
            total,
            self.history.last().accuracy if self.history.last() else 0.0,
        )
        return self.history
