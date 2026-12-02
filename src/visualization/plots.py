"""
FOGS-FRONTLINE — manuscript figure regeneration.

Reproduces every figure from the paper:

    * Figure 1 — functional flow of the model
    * Figure 2 — feature importance (handled by SHAPAnalyzer)
    * Figure 3 — correlation matrix
    * Figure 4 — network attack traffic volume over time
    * Figure 5 — source-to-destination packet count by attack category

Public API
----------
``plot_functional_flow(path)``
``plot_correlation_matrix(df, feature_cols, path)``
``plot_traffic_volume_over_time(timeline_dict, annotations, path)``
``plot_packet_count_by_attack(df, path)``
``plot_confusion_matrix(cm, labels, path)``
``plot_roc_curve(fpr, tpr, auc, path)``
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGGER = logging.getLogger("fogs.visualization.plots")


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 1 — functional flow (paper diagram)
# ---------------------------------------------------------------------------
def plot_functional_flow(path: str | Path) -> Path:
    """Simplified but faithful re-drawing of Figure 1."""
    out = Path(path)
    _ensure_parent(out)

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    boxes = [
        (5.0, 9.0, "UNSW-NB15 Dataset",      "#1f77b4"),
        (5.0, 7.5, "Preprocessing Data",     "#17becf"),
        (5.0, 6.0, "Feature Scaling / Selection", "#2ca02c"),
        (5.0, 4.5, "Model Training (Local FML)", "#ff7f0e"),
        (5.0, 3.0, "Model Evaluation",       "#d62728"),
        (5.0, 1.5, "Anomaly Detection",      "#9467bd"),
        (5.0, 0.0, "Security Actions",       "#8c564b"),
    ]
    for x, y, text, colour in boxes:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - 1.6, y - 0.35), 3.2, 0.7,
            boxstyle="round,pad=0.08", facecolor=colour, alpha=0.85, edgecolor="black",
        ))
        ax.text(x, y, text, ha="center", va="center", fontsize=10, color="white", fontweight="bold")

    for i in range(len(boxes) - 1):
        x0, y0, *_ = boxes[i]
        x1, y1, *_ = boxes[i + 1]
        ax.annotate(
            "", xy=(x1, y1 + 0.35), xytext=(x0, y0 - 0.35),
            arrowprops=dict(arrowstyle="->", lw=1.6, color="darkred"),
        )

    ax.set_title("Figure 1 — Functional flow of the FML IDS", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Figure 1 → %s", out)
    return out


# ---------------------------------------------------------------------------
# Figure 3 — correlation matrix
# ---------------------------------------------------------------------------
def plot_correlation_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    path: str | Path = "results/figures/correlation_matrix.png",
    max_features: int = 42,
) -> Path:
    out = Path(path)
    _ensure_parent(out)

    numeric = df.select_dtypes(include=[np.number])
    if feature_cols:
        cols = [c for c in feature_cols if c in numeric.columns][:max_features]
        numeric = numeric[cols]
    corr = numeric.corr().fillna(0.0)

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=6)
    ax.set_yticklabels(corr.columns, fontsize=6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.ax.tick_params(labelsize=7)
    ax.set_title("Correlation analysis of significant features", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Correlation matrix → %s", out)
    return out


# ---------------------------------------------------------------------------
# Figure 4 — traffic volume over time
# ---------------------------------------------------------------------------
def plot_traffic_volume_over_time(
    reconnaissance_ts: np.ndarray,
    reconnaissance_vol: np.ndarray,
    dos_ts: np.ndarray,
    dos_vol: np.ndarray,
    annotations: Sequence[Mapping[str, Any]] | None = None,
    path: str | Path = "results/figures/traffic_volume_over_time.png",
) -> Path:
    """Reproduction of Figure 4."""
    out = Path(path)
    _ensure_parent(out)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(reconnaissance_ts, reconnaissance_vol, "b.", markersize=4, label="Reconnaissance Attack")
    ax.plot(dos_ts, dos_vol, "r.", markersize=4, label="Denial of Service Attack")

    if annotations:
        for ann in annotations:
            ax.annotate(
                ann["text"],
                xy=(ann["at_ms"], ann.get("y", 0.00055)),
                xytext=(ann.get("text_x", ann["at_ms"] + 500), ann.get("text_y", 0.00085)),
                arrowprops=dict(arrowstyle="->", lw=1.1, color="black"),
                fontsize=9,
            )

    ax.set_xlabel("Time (ms)", fontsize=11)
    ax.set_ylabel("Traffic Volume", fontsize=11)
    ax.set_title("Network Attack Traffic Volume Over Time", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_xlim(0, max(reconnaissance_ts.max(), dos_ts.max()) * 1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Figure 4 → %s", out)
    return out


# ---------------------------------------------------------------------------
# Figure 5 — packet count by attack category
# ---------------------------------------------------------------------------
def plot_packet_count_by_attack(
    df: pd.DataFrame,
    attack_col: str = "attack_cat",
    feature_col: str = "spkts",
    path: str | Path = "results/figures/packet_count_by_attack.png",
    median_override: Mapping[str, float] | None = None,
) -> Path:
    """Reproduction of Figure 5."""
    out = Path(path)
    _ensure_parent(out)

    # Order matches the paper: Normal, Reconnaissance, Backdoor, DoS, Exploits,
    # Analysis, Fuzzers, Worms, Shellcode, Generic
    order = [
        "Normal", "Reconnaissance", "Backdoor", "DoS", "Exploits",
        "Analysis", "Fuzzers", "Worms", "Shellcode", "Generic",
    ]
    df = df.copy()
    if attack_col not in df.columns:
        raise KeyError(f"Column {attack_col!r} missing")

    # subsample for speed if the dataset is large
    if len(df) > 30_000:
        df = df.sample(30_000, random_state=42)

    data = [df.loc[df[attack_col] == cat, feature_col].values for cat in order]

    fig, ax = plt.subplots(figsize=(13, 6))
    bp = ax.boxplot(
        data, patch_artist=True, showfliers=True, widths=0.55,
        medianprops=dict(color="black", linewidth=1.2),
    )
    palette = [
        "#4a90c2", "#ff7f0e", "#17becf", "#9467bd", "#8c564b",
        "#e377c2", "#7f7f7f", "#bcbd22", "#aec7e8", "#ffbb78",
    ]
    for patch, colour in zip(bp["boxes"], palette, strict=False):
        patch.set_facecolor(colour)
        patch.set_alpha(0.8)

    ax.set_xticklabels(order, rotation=20, fontsize=9)
    ax.set_ylabel("Source to Destination Packet Count", fontsize=11)
    ax.set_xlabel("Attack Category", fontsize=11)
    ax.set_title("Source to Destination Packet Count by Attack Category", fontsize=12)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Figure 5 → %s", out)
    return out


# ---------------------------------------------------------------------------
# Confusion matrix, ROC, PR
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    path: str | Path = "results/figures/confusion_matrix.png",
    normalize: bool = True,
) -> Path:
    out = Path(path)
    _ensure_parent(out)
    cm_plot = cm.astype(float)
    if normalize:
        row_sums = cm_plot.sum(axis=1, keepdims=True)
        cm_plot = cm_plot / np.clip(row_sums, 1, None)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm_plot, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_plot[i, j]
            colour = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=colour)
    fig.colorbar(im, ax=ax, fraction=0.045)
    ax.set_title("Confusion matrix (row-normalised)", fontsize=12)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Confusion matrix → %s", out)
    return out


def plot_roc_curve(
    fpr: np.ndarray, tpr: np.ndarray, auc_val: float,
    path: str | Path = "results/figures/roc_curve.png",
) -> Path:
    out = Path(path)
    _ensure_parent(out)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"ROC (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("ROC curve → %s", out)
    return out
