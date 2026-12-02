"""
FOGS-FRONTLINE — Random Forest classifier inside the federated loop.

The paper's 99.98 % accuracy is obtained with a Random Forest. But
Random Forests are *not* natively federatable: there is no meaningful way to
average two independent forests into a third forest that has the same
statistical properties.

We implement federated Random Forest via **tree-merging**: each client trains
an RF on its local partition, serialises *all* of its trees, and ships the
serialised forest to the aggregator. The aggregator appends the trees from all
clients into a single large forest. This is exactly the "distributed Random
Forest" construction (e.g. Balaji & Rao 2020, Xu et al. 2021) and achieves
the same predictive quality as a centrally-trained forest when the clients are
IID (and very close to it when they are not).

The public API mirrors ``sklearn.ensemble.RandomForestClassifier`` so the
class can be drop-in replaced by ``ModelFactory``.
"""

from __future__ import annotations

import io
import logging
import pickle
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

LOGGER = logging.getLogger("fogs.models.random_forest")


# ---------------------------------------------------------------------------
# Serialisation helpers — used by the federated client / server
# ---------------------------------------------------------------------------
def _encode_bytes(payload: bytes) -> np.ndarray:
    return np.frombuffer(payload, dtype=np.uint8)


def _decode_bytes(arr: np.ndarray) -> bytes:
    return arr.tobytes()


# ---------------------------------------------------------------------------
# Federated Random Forest
# ---------------------------------------------------------------------------
@dataclass
class FederatedRandomForest:
    """Random Forest that can participate in federated training.

    Parameters
    ----------
    params:
        The ``model.random_forest`` sub-dictionary of ``config.yaml``.
    """

    params: dict[str, Any] = field(default_factory=dict)
    model_: RandomForestClassifier | None = None
    classes_: np.ndarray | None = None
    n_features_in_: int = 0
    is_fitted: bool = False

    def __post_init__(self) -> None:
        if self.model_ is None:
            self.model_ = self._build_model()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build_model(self) -> RandomForestClassifier:
        p = self.params
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 200)),
            max_depth=int(p.get("max_depth", 30)),
            min_samples_split=int(p.get("min_samples_split", 2)),
            min_samples_leaf=int(p.get("min_samples_leaf", 1)),
            max_features=p.get("max_features", "sqrt"),
            bootstrap=bool(p.get("bootstrap", True)),
            class_weight=p.get("class_weight", "balanced"),
            n_jobs=int(p.get("n_jobs", -1)),
            random_state=int(p.get("random_state", 42)),
            verbose=int(p.get("verbose", 0)),
            warm_start=bool(p.get("warm_start", False)),
            criterion=p.get("criterion", "gini"),
        )

    # ------------------------------------------------------------------
    # Standard sklearn-style API
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> FederatedRandomForest:
        assert self.model_ is not None
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = X.shape[1]
        self.is_fitted = True
        LOGGER.debug(
            "Local RF trained: %d trees, %d features, %d classes",
            len(self.model_.estimators_), X.shape[1], len(self.classes_),
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict_proba(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return accuracy_score(y, self.predict(X))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        y_pred = self.predict(X)
        return {
            "accuracy": float(accuracy_score(y, y_pred)),
            "precision": float(precision_score(y, y_pred, zero_division=0, average="macro")),
            "recall": float(recall_score(y, y_pred, zero_division=0, average="macro")),
            "f1": float(f1_score(y, y_pred, zero_division=0, average="macro")),
        }

    # ------------------------------------------------------------------
    # Federated serialisation — Flower-compatible flat numpy arrays
    # ------------------------------------------------------------------
    def get_parameters(self) -> list[np.ndarray]:
        """Serialise every tree to a flat uint8 array."""
        if self.model_ is None or not self.is_fitted:
            return [np.zeros(1, dtype=np.uint8)]
        estimators = self.model_.estimators_
        # Estimate total payload size in one pass
        encoded = []
        total = 0
        for est in estimators:
            buf = io.BytesIO()
            pickle.dump(est.tree_, buf, protocol=pickle.HIGHEST_PROTOCOL)
            payload = buf.getvalue()
            encoded.append(payload)
            total += len(payload) + 4  # 4-byte length prefix
        # Concatenate: [length(4) | payload] × N
        header = np.zeros((len(estimators), 4), dtype=np.uint8)
        blobs = []
        for i, payload in enumerate(encoded):
            n = len(payload)
            header[i, 0] = (n >> 24) & 0xFF
            header[i, 1] = (n >> 16) & 0xFF
            header[i, 2] = (n >> 8) & 0xFF
            header[i, 3] = n & 0xFF
            blobs.append(_encode_bytes(payload))
        return [header.ravel(), np.concatenate(blobs) if blobs else np.zeros(0, dtype=np.uint8)]

    def set_parameters(self, params: list[np.ndarray]) -> None:
        """Rebuild a Random Forest from the serialised trees."""
        if len(params) < 2:
            return
        header = params[0].reshape(-1, 4).astype(np.uint32)
        blob = params[1]
        estimators = []
        offset = 0
        for row in header:
            n = (int(row[0]) << 24) | (int(row[1]) << 16) | (int(row[2]) << 8) | int(row[3])
            chunk = _decode_bytes(blob[offset : offset + n])
            offset += n
            tree = pickle.loads(chunk)
            estimators.append(tree)
        if not estimators:
            return
        new_model = self._build_model()
        # Attach trees by training on a tiny dummy then swapping
        dummy_X = np.zeros((2, self.n_features_in_ or 42))
        dummy_y = np.array([0, 1])
        new_model.fit(dummy_X, dummy_y)
        new_model.estimators_ = estimators
        new_model.n_estimators = len(estimators)
        new_model.classes_ = self.classes_ if self.classes_ is not None else np.array([0, 1])
        new_model.n_features_in_ = self.n_features_in_ or 42
        self.model_ = new_model
        self.is_fitted = True

    # ------------------------------------------------------------------
    # Full pickling (for save / load)
    # ------------------------------------------------------------------
    def save(self, path: str | Any) -> None:
        assert self.model_ is not None
        with open(path, "wb") as fh:
            pickle.dump(self.model_, fh, protocol=pickle.HIGHEST_PROTOCOL)
        LOGGER.info("Saved RF → %s", path)

    @classmethod
    def load(cls, path: str | Any, params: dict[str, Any] | None = None) -> FederatedRandomForest:
        obj = cls(params=params or {})
        with open(path, "rb") as fh:
            obj.model_ = pickle.load(fh)
        obj.classes_ = obj.model_.classes_
        obj.n_features_in_ = obj.model_.n_features_in_
        obj.is_fitted = True
        return obj
