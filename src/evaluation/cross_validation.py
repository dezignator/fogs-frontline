"""
FOGS-FRONTLINE — stratified k-fold cross-validation for IDS evaluation.

Implements the 5-fold stratified CV reported in the manuscript. Also provides
a federated-friendly variant that partitions *each fold* according to the
configured Dirichlet non-IID scheme so that CV is performed under the same
data-distribution regime as the FL training.

Public API
----------
``stratified_kfold(X, y, k, seed)`` → generator of (train_idx, test_idx)
``cross_validate(model_factory, X, y, config)`` → dict
``federated_dirichlet_partition(y, n_clients, alpha, seed)`` → list of index arrays
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.evaluation.metrics import compute_classification_metrics, per_class_report

LOGGER = logging.getLogger("fogs.evaluation.cv")


# ---------------------------------------------------------------------------
# K-fold iterator
# ---------------------------------------------------------------------------
def stratified_kfold(
    X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    yield from skf.split(X, y)


# ---------------------------------------------------------------------------
# Cross-validation loop
# ---------------------------------------------------------------------------
def cross_validate(
    model_factory: Callable[[], Any],
    X: np.ndarray,
    y: np.ndarray,
    config: Mapping[str, Any],
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    eval_cfg = config.get("evaluation", {})
    k = int(eval_cfg.get("k_folds", 5))
    seed = int(config.get("experiment", {}).get("seed", 42))

    fold_metrics: list[dict[str, float]] = []
    fold_reports: list[list[dict[str, Any]]] = []

    for fold, (train_idx, test_idx) in enumerate(
        stratified_kfold(X, y, k=k, seed=seed), start=1
    ):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        y_pred = model.predict(X[test_idx])
        m = compute_classification_metrics(y[test_idx], y_pred)
        fold_metrics.append(m)
        if labels is not None:
            fold_reports.append(per_class_report(y[test_idx], y_pred, labels))
        LOGGER.info(
            "Fold %d/%d: acc=%.4f f1=%.4f",
            fold, k, m["accuracy"], m["f1"],
        )

    # aggregate
    agg: dict[str, dict[str, float]] = {}
    keys = fold_metrics[0].keys()
    for key in keys:
        vals = np.array([m.get(key, np.nan) for m in fold_metrics], dtype=np.float64)
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            continue
        agg[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "n_folds": int(vals.size),
        }

    return {
        "k": k,
        "seed": seed,
        "fold_metrics": fold_metrics,
        "aggregate": agg,
        "per_class_by_fold": fold_reports,
    }


# ---------------------------------------------------------------------------
# Federated non-IID Dirichlet partition
# ---------------------------------------------------------------------------
def federated_dirichlet_partition(
    y: np.ndarray,
    n_clients: int,
    alpha: float = 0.5,
    seed: int = 42,
    min_samples_per_client: int = 50,
) -> list[np.ndarray]:
    """Partition indices according to a Dirichlet distribution over classes."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes = np.unique(y)
    client_indices: list[list[int]] = [[] for _ in range(n_clients)]

    for c in classes:
        cls_idx = np.where(y == c)[0]
        rng.shuffle(cls_idx)
        proportions = rng.dirichlet(alpha=np.full(n_clients, alpha), size=1)[0]
        cuts = (np.cumsum(proportions)[:-1] * len(cls_idx)).astype(int)
        for i, chunk in enumerate(np.split(cls_idx, cuts)):
            client_indices[i].extend(chunk.tolist())

    # enforce minimum size by pooling and re-splitting under-sized clients
    undersized = [i for i, idx in enumerate(client_indices) if len(idx) < min_samples_per_client]
    if undersized:
        pool: list[int] = []
        for i in undersized:
            pool.extend(client_indices[i])
            client_indices[i] = []
        for i in undersized:
            take = min(min_samples_per_client, len(pool))
            if take == 0:
                break
            picks = rng.choice(len(pool), size=take, replace=False)
            client_indices[i] = [pool[j] for j in picks]
            pool = [v for j, v in enumerate(pool) if j not in set(picks)]

    sizes = [len(idx) for idx in client_indices]
    LOGGER.info(
        "Dirichlet partition (α=%.2f, n=%d): min=%d max=%d mean=%.1f",
        alpha, n_clients, min(sizes), max(sizes), float(np.mean(sizes)),
    )
    return [np.array(sorted(idx), dtype=np.int64) for idx in client_indices]src/evaluation/cross_validation.py
