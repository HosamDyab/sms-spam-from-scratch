"""Cross-validation metrics."""

from __future__ import annotations

from .data import Sample, folds
from .model import NaiveBayes


def confusion(model: NaiveBayes, samples: list[Sample], threshold: float) -> tuple[int, int, int, int]:
    tp = fp = fn = tn = 0
    for label, text in samples:
        flagged = model.spam_probability(text) >= threshold
        if label == "spam":
            tp, fn = tp + flagged, fn + (not flagged)
        else:
            fp, tn = fp + flagged, tn + (not flagged)
    return tp, fp, fn, tn


def cross_validate(samples: list[Sample], threshold: float = 0.9) -> dict[str, float]:
    totals = [0, 0, 0, 0]
    for train, test in folds(samples):
        result = confusion(NaiveBayes().fit(train), test, threshold)
        totals = [a + b for a, b in zip(totals, result, strict=True)]
    tp, fp, fn, tn = totals
    precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": (tp + tn) / sum(totals),
            "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn), "false_positive_rate": fp / (fp + tn)}
