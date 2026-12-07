"""Classification metrics: accuracy, macro precision/recall/F1, and confusion matrix."""

from collections import defaultdict
from typing import Any


def compute_classification_metrics(
    y_true: list[str], y_pred: list[str]
) -> dict[str, Any]:
    """Compute accuracy, macro precision/recall/F1, per-class stats, and confusion matrix."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length.")

    labels = sorted(set(y_true) | set(y_pred))
    matrix: dict[str, dict[str, int]] = {
        t: {p: 0 for p in labels} for t in labels
    }
    correct = 0
    for truth, pred in zip(y_true, y_pred):
        matrix[truth][pred] += 1
        if truth == pred:
            correct += 1

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for label in labels:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in labels if other != label)
        fn = sum(matrix[label][other] for other in labels if other != label)
        support = sum(matrix[label].values())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[label] = {
            "support": support,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

    n = len(y_true)
    return {
        "total": n,
        "accuracy": round(correct / n, 4),
        "macro_precision": round(sum(precisions) / len(precisions), 4),
        "macro_recall": round(sum(recalls) / len(recalls), 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "per_class": per_class,
        "labels": labels,
        "confusion_matrix": matrix,
    }


def percentile_ms(values: list[float], pct: float) -> float:
    """Compute a simple linear percentile over millisecond timings."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)
