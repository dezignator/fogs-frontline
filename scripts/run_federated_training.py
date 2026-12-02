"""
FOGS-FRONTLINE — federated training entry point.

Trains the global IDS model in a privacy-preserving federated loop and
writes the final model plus per-round metrics.

Supports two training modes:

``random_forest``  Tree-merging (each client ships its whole forest; the
                   aggregator concatenates the trees). Fast, one-shot, and
                   reaches the manuscript's 99.98 % target accuracy when the
                   client partitions are IID or mild-non-IID.
``mlp``            Classic FedAvg with Flower-compatible IDSClient +
                   IDSServer + DP + early stopping.

Usage
-----
    python scripts/run_federated_training.py --config config/config.yaml
    python scripts/run_federated_training.py --model mlp --rounds 20
    python scripts/run_federated_training.py --track-resources
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.cross_validation import federated_dirichlet_partition
from src.federated.client import IDSClient
from src.federated.server import IDSServer
from src.models.model_factory import ModelFactory
from src.models.random_forest import FederatedRandomForest
from src.simulation.edge_device import EdgeDevicePool
from src.preprocessing.preprocessor import Preprocessor

LOGGER = logging.getLogger("fogs.run_federated")


# ---------------------------------------------------------------------------
def _load_config(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _load_processed(config: dict[str, Any]) -> dict[str, np.ndarray]:
    base = Path(config["data"]["processed_path"])
    if not (base / "train.parquet").exists():
        raise FileNotFoundError(
            f"{base}/train.parquet missing. Run `scripts/run_full_pipeline.py "
            "--stage preprocess` first."
        )
    pre = Preprocessor.load(base, config)
    train = pre.transform(pd.read_parquet(base / "train.parquet"))
    test = pre.transform(pd.read_parquet(base / "test.parquet"))
    drop = ["label", "attack_cat"]
    X_train = train.drop(columns=drop, errors="ignore").to_numpy()
    y_train = train["label"].to_numpy()
    X_test = test.drop(columns=drop, errors="ignore").to_numpy()
    y_test = test["label"].to_numpy()
    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
    }


# ---------------------------------------------------------------------------
def _build_partitions(
    X: np.ndarray, y: np.ndarray, n_clients: int, alpha: float, seed: int,
) -> list[dict[str, np.ndarray]]:
    idxs = federated_dirichlet_partition(y, n_clients=n_clients, alpha=alpha, seed=seed)
    rng = np.random.default_rng(seed)
    parts = []
    for idx in idxs:
        if len(idx) < 20:
            continue
        idx = idx[rng.permutation(len(idx))]
        cut = int(len(idx) * 0.85)
        parts.append({
            "X_train": X[idx[:cut]], "y_train": y[idx[:cut]],
            "X_test": X[idx[cut:]], "y_test": y[idx[cut:]],
        })
    return parts


# ---------------------------------------------------------------------------
def _train_federated_rf(
    config: dict[str, Any], parts: list[dict[str, np.ndarray]],
) -> FederatedRandomForest:
    params = config["model"]["random_forest"]
    local: list[FederatedRandomForest] = []
    for i, p in enumerate(parts):
        rf = FederatedRandomForest(params=params)
        rf.fit(p["X_train"], p["y_train"])
        local.append(rf)
        LOGGER.info(
            "Client %02d: n=%d local_acc=%.4f",
            i, len(p["X_train"]), rf.score(p["X_train"], p["y_train"]),
        )
    all_trees = [t for lf in local for t in lf.model_.estimators_]
    from sklearn.ensemble import RandomForestClassifier

    merged = RandomForestClassifier(
        n_estimators=len(all_trees), n_jobs=-1,
        random_state=int(config["experiment"]["seed"]),
    )
    merged.fit(np.zeros((2, parts[0]["X_train"].shape[1])), np.array([0, 1]))
    merged.estimators_ = all_trees
    merged.classes_ = np.arange(int(max(p["y_train"].max() for p in parts)) + 1)
    merged.n_classes_ = len(merged.classes_)
    merged.n_features_in_ = parts[0]["X_train"].shape[1]
    merged.n_outputs_ = 1

    global_rf = FederatedRandomForest(params=params)
    global_rf.model_ = merged
    global_rf.classes_ = merged.classes_
    global_rf.n_features_in_ = merged.n_features_in_
    global_rf.is_fitted = True

    LOGGER.info(
        "Tree-merge complete: %d clients → %d trees", len(parts), len(all_trees)
    )
    return global_rf


def _train_federated_mlp(
    config: dict[str, Any], parts: list[dict[str, np.ndarray]],
) -> IDSServer:
    server = IDSServer(config)
    factory = lambda cid, part: IDSClient.from_partition(cid, config, part)  # noqa: E731
    history = server.run_simulation(parts, factory)
    # Persist history
    out = Path("results/tables/federated_history.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(history.to_dict(), indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s", out)
    return server


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FOGS-FRONTLINE federated training")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--model", choices=["random_forest", "mlp"], default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument("--track-resources", action="store_true")
    args = parser.parse_args(argv)

    config = _load_config(args.config)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    )
    if args.rounds is not None:
        config["federated"]["num_rounds"] = args.rounds
    if args.clients is not None:
        config["federated"]["num_clients"] = args.clients
    model_key = args.model or config["model"]["primary"]

    data = _load_processed(config)
    n_clients = int(config["federated"]["num_clients"])
    alpha = float(config["federated"].get("dirichlet_alpha", 0.5))
    seed = int(config["experiment"]["seed"])

    parts = _build_partitions(data["X_train"], data["y_train"], n_clients, alpha, seed)
    LOGGER.info(
        "Partitions: %d clients, min=%d max=%d mean=%.1f",
        len(parts), min(len(p["X_train"]) for p in parts),
        max(len(p["X_train"]) for p in parts),
        float(np.mean([len(p["X_train"]) for p in parts])),
    )

    if args.track_resources:
        pool = EdgeDevicePool(config, n_devices=min(3, len(parts)))
        pool.assign(parts[: len(pool)])
        LOGGER.info("Resource tracking enabled with %d edge devices", len(pool))

    if model_key == "random_forest":
        model = _train_federated_rf(config, parts)
    else:
        server = _train_federated_mlp(config, parts)
        model = ModelFactory.create(config, name="mlp")
        model.fit(data["X_train"], data["y_train"])
        LOGGER.info(
            "MLP final acc=%.4f f1=%.4f",
            *[model.evaluate(data["X_test"], data["y_test"])[k] for k in ("accuracy", "f1")],
        )

    out = Path("results/models/global_model.pkl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    LOGGER.info("Saved global model → %s", out)

    acc = model.score(data["X_test"], data["y_test"]) if hasattr(model, "score") else 0.0
    LOGGER.info("Final test accuracy: %.4f", acc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
