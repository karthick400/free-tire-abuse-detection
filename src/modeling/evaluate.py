"""Threshold selection, metrics, plots, and error analysis for traditional ML models."""

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import METRICS_PATH


METRIC_COLUMNS = [
    "model",
    "feature_set",
    "threshold_rule",
    "threshold",
    "split",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "fpr",
    "balanced_accuracy",
]


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Return true negatives, false positives, false negatives, and true positives."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return tn, fp, fn, tp


def binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict:
    """Calculate the requested binary classification metrics without target encoding."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    balanced_accuracy = (recall + specificity) / 2
    accuracy = (tp + tn) / len(y_true)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "balanced_accuracy": balanced_accuracy,
        "accuracy": accuracy,
        "roc_auc": roc_auc(y_true, y_score),
        "pr_auc": average_precision(y_true, y_score),
        "confusion_matrix": np.array([[tn, fp], [fn, tp]], dtype=int),
    }


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC with a rank-based implementation."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    positives = y_score[y_true == 1]
    negatives = y_score[y_true == 0]
    if not len(positives) or not len(negatives):
        return float("nan")
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    positive_rank_sum = ranks[y_true == 1].sum()
    return float(
        (positive_rank_sum - len(positives) * (len(positives) + 1) / 2)
        / (len(positives) * len(negatives))
    )


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute average precision (area under the precision-recall step curve)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    order = np.argsort(-y_score, kind="stable")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    predicted = np.arange(1, len(y_sorted) + 1)
    precision = tp / predicted
    return float(np.sum(precision * y_sorted) / np.sum(y_true)) if np.sum(y_true) else 0.0


def select_thresholds(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Select maximum-F1 and constrained-recall thresholds on validation data only."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    thresholds = np.unique(np.concatenate([[0.0], y_score, [1.0]]))
    candidates = []
    for threshold in thresholds:
        metrics = binary_metrics(y_true, y_score, float(threshold))
        candidates.append({
            "threshold": float(threshold),
            "f1": metrics["f1"],
            "recall": metrics["recall"],
            "fpr": metrics["fpr"],
        })

    candidate_frame = pd.DataFrame(candidates)
    max_f1 = candidate_frame["f1"].max()
    max_f1_row = candidate_frame[candidate_frame["f1"].eq(max_f1)].iloc[0]

    allowed = candidate_frame[candidate_frame["fpr"] <= 0.05]
    if allowed.empty:
        recall_row = candidate_frame.sort_values(
            ["fpr", "threshold"],
            ascending=[True, False],
        ).iloc[0]
    else:
        recall_row = allowed.sort_values(
            ["recall", "f1", "threshold"],
            ascending=[False, False, False],
        ).iloc[0]

    return {
        "maximum_f1": float(max_f1_row["threshold"]),
        "recall_fpr_lte_5pct": float(recall_row["threshold"]),
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    """Save a labelled binary confusion matrix."""
    matrix = confusion_counts(y_true, y_pred)
    tn, fp, fn, tp = matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow([[tn, fp], [fn, tp]], cmap="Blues")
    ax.set_xticks([0, 1], ["Genuine", "Abusive"])
    ax.set_yticks([0, 1], ["Genuine", "Abusive"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                str([[tn, fp], [fn, tp]][row][column]),
                ha="center",
                va="center",
            )
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def append_metrics(rows: Iterable[dict]) -> pd.DataFrame:
    """Append model metrics and retain the GNN-compatible fixed schema."""
    incoming = pd.DataFrame(list(rows))
    incoming = incoming.reindex(columns=METRIC_COLUMNS)
    if METRICS_PATH.exists():
        existing = pd.read_csv(METRICS_PATH)
        combined = pd.concat([existing, incoming], ignore_index=True)
    else:
        combined = incoming
    combined = combined.drop_duplicates(
        subset=["model", "feature_set", "threshold_rule", "split"],
        keep="last",
    )
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(METRICS_PATH, index=False)
    return combined
