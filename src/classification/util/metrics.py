"""The one loss/metric definition used by Train, Full Train and Predict."""
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    matthews_corrcoef, precision_score, roc_auc_score,
)

METRIC_NAMES = ["AUC", "AP", "MCC", "SN", "SP", "ACC", "Precision", "F1", "TP", "TN", "FP", "FN"]


def classification_loss(logits, labels):
    if logits.shape != (len(labels), 2) or not torch.isfinite(logits).all():
        raise ValueError("Expected finite logits[B,2]")
    if labels.dtype != torch.long or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Expected binary long labels; positive class is 1")
    return torch.nn.functional.cross_entropy(logits, labels)


def calculate_metrics(labels, probabilities, threshold=0.5):
    """AP is sklearn average precision (step integral), not trapezoidal PR-AUC."""
    y = np.asarray(labels)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Require equally sized, nonempty 1D labels/probabilities")
    if not np.isin(y, [0, 1]).all() or set(y) != {0, 1}:
        raise ValueError("Both binary classes required to calculate AUC")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Nonfinite or out-of-range probability")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {
        "AUC": float(roc_auc_score(y, p)),
        "AP": float(average_precision_score(y, p)),
        "MCC": float(matthews_corrcoef(y, pred)),
        "SN": tp / (tp + fn), "SP": tn / (tn + fp),
        "ACC": float(accuracy_score(y, pred)),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }


def selection_score(metrics):
    return (0.30 * metrics["AUC"] + 0.30 * ((metrics["MCC"] + 1) / 2)
            + 0.20 * metrics["ACC"] + 0.20 * metrics["SN"])
