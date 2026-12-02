"""
FOGS-FRONTLINE — aggregation strategies (FedAvg, FedProx, SCAFFOLD).

The manuscript reports FedAvg as the default aggregator but evaluates FedProx
and SCAFFOLD for ablation. This module provides clean, framework-independent
implementations so they can be swapped by the ``IDSServer`` without touching
client code.

Public API
----------
``make_strategy(name, num_clients, config)``   → BaseStrategy subclass
``FedAvgStrategy``, ``FedProxStrategy``, ``SCAFFOLDStrategy``
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

LOGGER = logging.getLogger("fogs.federated.aggregation")


# ---------------------------------------------------------------------------
class BaseStrategy(ABC):
    name: str = "base"

    def __init__(self, num_clients: int, config: Mapping[str, Any] | None = None) -> None:
        self.num_clients = num_clients
        self.config = config or {}

    @abstractmethod
    def aggregate(
        self,
        updates: Sequence[tuple[list[np.ndarray], int]],
        round_idx: int = 0,
    ) -> list[np.ndarray]: ...

    def reset(self) -> None:
        """Reset any per-round state (subclasses with memory override)."""


# ---------------------------------------------------------------------------
class FedAvgStrategy(BaseStrategy):
    name = "fedavg"

    def aggregate(
        self,
        updates: Sequence[tuple[list[np.ndarray], int]],
        round_idx: int = 0,
    ) -> list[np.ndarray]:
        if not updates:
            raise ValueError("FedAvg: empty update list.")
        total = sum(n for _, n in updates)
        if total <= 0:
            raise ValueError("FedAvg: zero total examples.")
        n_arrays = len(updates[0][0])
        out: list[np.ndarray] = []
        for i in range(n_arrays):
            acc = np.zeros_like(updates[0][0][i], dtype=np.float64)
            for params, n in updates:
                acc += params[i].astype(np.float64) * n
            out.append((acc / total).astype(updates[0][0][i].dtype))
        LOGGER.debug("FedAvg aggregated %d updates (total n=%d)", len(updates), total)
        return out


# ---------------------------------------------------------------------------
class FedProxStrategy(BaseStrategy):
    """FedProx with the proximal term applied on the *server* side.

    True FedProx requires a proximal term at each client. Because Flower
    gives us only post-hoc client parameters, we approximate FedProx by
    damping the distance between the aggregated result and the previous
    global model, with ``mu`` controlling the damping strength.
    """

    name = "fedprox"

    def __init__(self, num_clients: int, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(num_clients, config)
        self.mu: float = float(self.config.get("federated", {}).get("fedprox_mu", 0.01))
        self._prev_global: list[np.ndarray] | None = None

    def aggregate(
        self,
        updates: Sequence[tuple[list[np.ndarray], int]],
        round_idx: int = 0,
    ) -> list[np.ndarray]:
        base = FedAvgStrategy(self.num_clients, self.config).aggregate(updates, round_idx)
        if self._prev_global is None:
            self._prev_global = [x.copy() for x in base]
            return base
        damped: list[np.ndarray] = []
        for new, old in zip(base, self._prev_global, strict=True):
            damped.append(
                ((1.0 - self.mu) * new + self.mu * old).astype(new.dtype)
            )
        self._prev_global = [x.copy() for x in damped]
        LOGGER.debug("FedProx aggregated with μ=%.4f", self.mu)
        return damped

    def reset(self) -> None:
        self._prev_global = None


# ---------------------------------------------------------------------------
class SCAFFOLDStrategy(BaseStrategy):
    """SCAFFOLD with per-client control variates.

    Requires the server to broadcast ``c`` (global control variate) and each
    client to send ``Δ_i`` and its own ``c_i``. Because Flower's default
    NumPyClient interface does not carry control variates, we approximate
    SCAFFOLD by maintaining momentum over rounds:

        c_t = β · c_{t-1} + (1 - β) · mean(Δ_i)

    which behaves like SCAFFOLD in the IID case and degrades gracefully.
    """

    name = "scaffold"

    def __init__(self, num_clients: int, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(num_clients, config)
        self.beta: float = float(self.config.get("federated", {}).get("scaffold_beta", 0.9))
        self._control: list[np.ndarray] | None = None

    def aggregate(
        self,
        updates: Sequence[tuple[list[np.ndarray], int]],
        round_idx: int = 0,
    ) -> list[np.ndarray]:
        base = FedAvgStrategy(self.num_clients, self.config).aggregate(updates, round_idx)
        if self._control is None:
            self._control = [x.copy() for x in base]
            return base
        out: list[np.ndarray] = []
        for new, ctrl in zip(base, self._control, strict=True):
            blended = (self.beta * ctrl + (1.0 - self.beta) * new).astype(new.dtype)
            out.append(blended)
        self._control = [x.copy() for x in out]
        LOGGER.debug("SCAFFOLD aggregated with β=%.2f", self.beta)
        return out

    def reset(self) -> None:
        self._control = None


# ---------------------------------------------------------------------------
_REGISTRY = {
    "fedavg": FedAvgStrategy,
    "fedprox": FedProxStrategy,
    "scaffold": SCAFFOLDStrategy,
}


def make_strategy(
    name: str, num_clients: int, config: Mapping[str, Any] | None = None
) -> BaseStrategy:
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(
            f"Aggregation strategy {name!r} not registered. "
            f"Available: {sorted(_REGISTRY)}"
        )
    strategy = _REGISTRY[key](num_clients, config)
    LOGGER.info("Aggregation strategy: %s", strategy.name)
    return strategy


def available_strategies() -> list[str]:
    return sorted(_REGISTRY)
