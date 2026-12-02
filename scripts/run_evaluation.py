"""
FOGS-FRONTLINE — evaluation suite entry point.

Runs every evaluation reported in the manuscript and writes the artefacts
into ``results/tables/`` and ``results/figures/``:

    per_class.csv             per-class precision/recall/F1/support
    ablation.csv              centralised / FML / +DP / +SecAgg / ours
    privacy_tradeoff.csv      ε vs accuracy
    scalability.csv           clients × rounds × wall-clock
    bootstrap_ci.json         bootstrap confidence intervals
    overall_metrics.json      headline metrics (consumed by the dashboard)
    confusion_matrix.png
    roc_curve.png

Usage
-----
    python scripts/run_evaluation.py --config config/config.yaml
    python scripts/run_evaluation.py --skip-scalability
    python scripts/run_evaluation.py --epsilon 1.0 2.0 4.0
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

from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
)
from src.evaluation.performance_evaluator import PerformanceEvaluator
from src.visualization.plots import plot_confusion_matrix, plot_roc_curve

LOGGER = logging.getLogger("fogs.evaluation")


# ---------------------------------------------------------------------------
def _load_config(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _load_model() -> Any:
    path = Path("results/models/global_model.pkl")
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Run `scripts/run_federated_training.py` first."
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _load_test_split(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    from src.preprocessing.preprocessor import Preprocessor

    base = Path(config["data"]["processed_path"])
    pre = Preprocessor.load(base, config)
    test = pre.transform(pd.read_parquet(base / "test.parquet"))
    feature_cols = json.loads((base / "selected_features.json").read_text())
    X_test = test[feature_cols].to_numpy()
    y_test = test["label"].to_numpy()
    labels = config["data"]["attack_categories"]
    return X_test, y_test, labels


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FOGS-FRONTLINE evaluation suite")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--epsilon", type=float, nargs="+", default=None)
    parser.add_argument("--skip-scalability", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args(argv)

    config = _load_config(args.config)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    )

    model = _load_model()
    X_test, y_test, labels = _load_test_split(config)
    LOGGER.info("Evaluation set: %d samples × %d features", *X_test.shape)

    evaluator = PerformanceEvaluator(config)
    labels = config["data"]["attack_categories"]

    # ---- per-class + overall ----
    single = evaluator.evaluate_single(model, X_test, y_test)
    per_class_df = pd.DataFrame(single["per_class"])
    tables_dir = Path("results/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    per_class_df.to_csv(tables_dir / "per_class.csv", index=False)
    (tables_dir / "bootstrap_ci.json").write_text(
        json.dumps(single["bootstrap_ci"], indent=2), encoding="utf-8"
    )
    LOGGER.info(
        "Per-class evaluation complete: acc=%.4f f1=%.4f",
        single["overall"]["accuracy"], single["overall"]["f1"],
    )

    # ---- confusion matrix + ROC ----
    y_pred = model.predict(X_test)
    cm = compute_confusion_matrix(y_true=y_test, y_pred=y_pred)
    plot_confusion_matrix(
        np.asarray(cm["matrix"]), cm["labels"],
        path=Path("results/figures/confusion_matrix.png"),
    )
    try:
        y_score = model.predict_proba(X_test)
        if hasattr(y_score, "shape") and y_score.ndim == 2:
            from sklearn.metrics import roc_curve, auc
            fpr, tpr, _ = roc_curve(y_test, y_score.max(axis=1))
            plot_roc_curve(fpr, tpr, auc(fpr, tpr), Path("results/figures/roc_curve.png"))
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Skipping ROC curve: %s", exc)

    # ---- ablation ----
    if not args.skip_ablation:
        ablation = evaluator.run_ablation(X_test, y_test)
        ablation.to_csv(tables_dir / "ablation.csv", index=False)

    # ---- privacy sweep ----
    eps = args.epsilon if args.epsilon else [float("inf"), 4.0, 2.0, 1.0, 0.5]
    privacy = evaluator.run_privacy_sweep(X_test, y_test, epsilons=eps)
    privacy.to_csv(tables_dir / "privacy_tradeoff.csv", index=False)

    # ---- scalability ----
    if not args.skip_scalability:
        scalability = evaluator.run_scalability(X_test, y_test, client_counts=[5, 10, 20])
        scalability.to_csv(tables_dir / "scalability.csv", index=False)

    # ---- headline ----
    headline = {
        "overall": single["overall"],
        "bootstrap_ci": single["bootstrap_ci"],
        "config": {
            "model": config["model"]["primary"],
            "num_clients": config["federated"]["num_clients"],
            "epsilon": config["privacy"]["differential_privacy"]["epsilon"],
        },
    }
    (tables_dir / "overall_metrics.json").write_text(
        json.dumps(headline, indent=2, default=str), encoding="utf-8"
    )
    LOGGER.info("Evaluation artefacts written to %s", tables_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
