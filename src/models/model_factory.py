"""
FOGS-FRONTLINE — central model factory.

Decouples model selection from the federated loop: both client and server
only ever call ``ModelFactory.create(config)``. New model families can be
registered without touching the federated code.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Mapping

from src.models.neural_network import IDSMLP
from src.models.random_forest import FederatedRandomForest

LOGGER = logging.getLogger("fogs.models.factory")

_REGISTRY: dict[str, Callable[[Mapping[str, Any]], Any]] = {}


def register(name: str) -> Callable[[Callable], Callable]:
    def deco(fn: Callable) -> Callable:
        _REGISTRY[name] = fn
        return fn
    return deco


@register("random_forest")
def _make_rf(config: Mapping[str, Any]) -> FederatedRandomForest:
    params = dict(config.get("model", {}).get("random_forest", {}))
    return FederatedRandomForest(params=params)


@register("mlp")
def _make_mlp(config: Mapping[str, Any]) -> IDSMLP:
    params = dict(config.get("model", {}).get("mlp", {}))
    return IDSMLP(params=params, n_classes=10)


class ModelFactory:
    @staticmethod
    def create(config: Mapping[str, Any], name: str | None = None) -> Any:
        key = name or config.get("model", {}).get("primary", "random_forest")
        if key not in _REGISTRY:
            raise KeyError(
                f"Model {key!r} not registered. Available: {sorted(_REGISTRY)}"
            )
        model = _REGISTRY[key](config)
        LOGGER.info("ModelFactory created %r (%s)", key, type(model).__name__)
        return model

    @staticmethod
    def available() -> list[str]:
        return sorted(_REGISTRY)
