"""
FOGS-FRONTLINE — MLP baseline used for ablation and DP-SGD experiments.

The paper's primary classifier is a Random Forest, but the ablation table
reports an MLP baseline (used to evaluate differential privacy effects, since
DP-SGD is only meaningful on differentiable models). This module provides a
PyTorch MLP with:

* configurable hidden layers
* dropout and L1/L2 regularisation
* a sklearn-compatible ``fit`` / ``predict`` interface
* ``get_parameters`` / ``set_parameters`` for Flower aggregation
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

LOGGER = logging.getLogger("fogs.models.neural_network")


class _MLPModule(nn.Module):
    def __init__(self, input_dim: int, hidden: list[int], n_classes: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        last = input_dim
        for h in hidden:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            last = h
        layers.append(nn.Linear(last, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class IDSMLP:
    """Federated MLP with sklearn-like interface."""

    params: dict[str, Any] = field(default_factory=dict)
    n_classes: int = 10
    input_dim: int = 0
    device: str = "cpu"

    _module: _MLPModule | None = None
    _optimizer: torch.optim.Optimizer | None = None
    is_fitted: bool = False

    def __post_init__(self) -> None:
        p = self.params
        self._hidden = list(p.get("hidden_layers", [128, 64, 32]))
        self._dropout = float(p.get("dropout", 0.30))
        self._lr = float(p.get("learning_rate", 1e-3))
        self._batch = int(p.get("batch_size", 64))
        self._epochs = int(p.get("epochs", 20))
        self._weight_decay = float(p.get("weight_decay", 1e-4))
        self._l1 = float(p.get("l1_reg", 1e-4))
        self._l2 = float(p.get("l2_reg", 1e-4))
        self._optim = str(p.get("optimizer", "adam")).lower()
        self.device = "cuda" if torch.cuda.is_available() and self.device == "cuda" else "cpu"

    def _ensure(self) -> None:
        if self._module is None:
            if self.input_dim == 0:
                raise RuntimeError("IDSMLP.fit must be called before accessing parameters.")
            self._module = _MLPModule(
                self.input_dim, self._hidden, self.n_classes, self._dropout
            ).to(self.device)
            if self._optim == "adam":
                self._optimizer = torch.optim.Adam(
                    self._module.parameters(), lr=self._lr,
                    weight_decay=self._weight_decay + self._l2,
                )
            else:
                self._optimizer = torch.optim.SGD(
                    self._module.parameters(), lr=self._lr, momentum=0.9,
                    weight_decay=self._weight_decay + self._l2,
                )

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> IDSMLP:
        if self.input_dim == 0:
            self.input_dim = int(X.shape[1])
        self._ensure()
        assert self._module is not None and self._optimizer is not None

        X_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        y_t = torch.as_tensor(y, dtype=torch.long, device=self.device)

        n = X_t.shape[0]
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self._batch, shuffle=True, drop_last=False
        )

        self._module.train()
        for epoch in range(self._epochs):
            total_loss = 0.0
            for xb, yb in loader:
                self._optimizer.zero_grad()
                logits = self._module(xb)
                loss = nn.functional.cross_entropy(logits, yb)
                # L1 on all weights
                if self._l1 > 0:
                    reg = sum(p.abs().sum() for p in self._module.parameters())
                    loss = loss + self._l1 * reg
                loss.backward()
                self._optimizer.step()
                total_loss += loss.item() * len(xb)
            avg = total_loss / max(n, 1)
            LOGGER.debug("MLP epoch %d/%d loss=%.4f", epoch + 1, self._epochs, avg)

        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._ensure()
        assert self._module is not None
        self._module.eval()
        with torch.no_grad():
            X_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
            logits = self._module(X_t)
            return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        y_pred = self.predict(X)
        return {
            "accuracy": float(accuracy_score(y, y_pred)),
            "precision": float(precision_score(y, y_pred, zero_division=0, average="macro")),
            "recall": float(recall_score(y, y_pred, zero_division=0, average="macro")),
            "f1": float(f1_score(y, y_pred, zero_division=0, average="macro")),
        }

    # ------------------------------------------------------------------
    def get_parameters(self) -> list[np.ndarray]:
        if self._module is None:
            return []
        return [p.detach().cpu().numpy() for p in self._module.parameters()]

    def set_parameters(self, params: list[np.ndarray]) -> None:
        self._ensure()
        assert self._module is not None
        with torch.no_grad():
            for p, new in zip(self._module.parameters(), params, strict=True):
                p.copy_(torch.as_tensor(new, dtype=p.dtype, device=p.device))
