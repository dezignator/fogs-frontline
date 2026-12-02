"""
FOGS-FRONTLINE — evaluation metrics.

Re-implements the metric suite used in the manuscript, plus additional
diagnostics (false-alarm rate, detection latency, bootstrap confidence
intervals) required to reproduce every table and figure.

Public API
----------
``compute_classification_metrics(y_true, y_pred, y_score=None, labels=None)``
``compute_confusion_matrix(y_true, y_pred, labels)``
``per_class_report(y_true, y_pred, labels)``
``bootstrap_ci(y_true, y_pred, metric_fn, n_resamples, confidence)``
``false_alarm_rate(y_true, y_pred)``
``detection_latency_proxy(y_pred, timestamps)``
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

LOGGER = logging.getLogger("fogs.evaluation.metrics")


# ---------------------------------------------------------------------------
# Core metric bundle
# ---------------------------------------------------------------------------
def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    average: str = "macro",
) -> dict[str, float]:
    """Full metric bundle used by every evaluation script."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    out: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }

    # ROC-AUC (binary or macro one-vs-rest)
    if y_score is not None:
        try:
            if y_score.ndim == 1 or y_score.shape[1] == 2:
                prob = y_score if y_score.ndim == 1 else y_score[:, 1]
                out["roc_auc"] = float(roc_auc_score(y_true, prob))
                fpr, tpr, _ = roc_curve(y_true, prob)
                out["roc_curve_area"] = float(auc(fpr, tpr))
                prec_c, rec_c, _ = precision_recall_curve(y_true, prob)
                out["pr_auc"] = float(auc(rec_c, prec_c))
            else:
                out["roc_auc"] = float(
                    roc_auc_score(y_true, y_score, multi_class="ovr", average=average)
                )
        except ValueError as exc:
            LOGGER.warning("AUC computation failed: %s", exc)

    # False-alarm rate: FP / (FP + TN)
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=np.unique(y_true)).ravel()[:4]
        out["false_alarm_rate"] = float(fp / max(fp + tn, 1))
        out["miss_rate"] = float(fn / max(fn + tp, 1))
        out["specificity"] = float(tn / max(tn + fp, 1))
    except ValueError:
        # multiclass — compute macro-FPR
        cm = confusion_matrix(y_true, y_pred, labels=np.unique(y_true))
        fprs = []
        for i in range(len(cm)):
            fp_i = cm[:, i].sum() - cm[i, i]
            tn_i = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
            fprs.append(fp_i / max(tn_i + fp_i, 1))
        out["false_alarm_rate"] = float(np.mean(fprs))

    return out


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------
def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = [str(v) for v in sorted(np.unique(np.concatenate([y_true, y_pred])))]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))) if all(
        isinstance(x, (int, np.integer)) for x in labels
    ) else None)
    return {"labels": list(labels), "matrix": cm.tolist()}


# ---------------------------------------------------------------------------
# Per-class report
# ---------------------------------------------------------------------------
def per_class_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
) -> list[dict[str, Any]]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    unique = sorted(set(np.unique(y_true)) | set(np.unique(y_pred)))
    rows = []
    for label in unique:
        tp = int(np.sum((y_pred == label) & (y_true == label)))
        fp = int(np.sum((y_pred == label) & (y_true != label)))
        fn = int(np.sum((y_pred != label) & (y_true == label)))
        support = int(np.sum(y_true == label))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        try:
            name = labels[int(label)]
        except (IndexError, ValueError, TypeError):
            name = str(label)
        rows.append(
            {
                "class": name,
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "support": support,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------
def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        vals[b] = metric_fn(y_true[idx], y_pred[idx])
    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(vals, alpha))
    hi = float(np.quantile(vals, 1 - alpha))
    return {
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "ci_low": lo,
        "ci_high": hi,
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# Domain-specific metrics
# ---------------------------------------------------------------------------
def false_alarm_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """FP / (FP + TN) treating label 1 as the positive class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    return float(fp / max(fp + tn, 1))


def detection_latency_proxy(
    y_pred: np.ndarray,
    timestamps: np.ndarray | None = None,
) -> float:
    """Mean gap between successive positive predictions (proxy for MTBD)."""
    y_pred = np.asarray(y_pred)
    positives = np.where(y_pred == 1)[0]
    if len(positives) < 2:
        return 0.0
    if timestamps is None:
        return float(np.mean(np.diff(positives)))
    return float(np.mean(np.diff(np.asarray(timestamps)[positives])))
