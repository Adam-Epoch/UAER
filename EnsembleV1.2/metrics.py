"""Evaluation metrics for binary benign (0) / malignant (1) classification.

`p` is the predicted probability of malignancy, `y` the true label and
`uncertainty` any per-image score where higher means less sure.
"""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve


def youden_threshold(p, y) -> float:
    """Threshold maximising sensitivity + specificity; choose it on validation data only."""
    fpr, tpr, thresholds = roc_curve(y, p)
    return float(np.clip(thresholds[np.argmax(tpr - fpr)], 0, 1))


def calibration_error(p, y, n_bins=15) -> float:
    """Adaptive ECE: equal-count bins over the confidence of the predicted class."""
    confidence = np.maximum(p, 1 - p)
    correct = ((p >= 0.5) == y).astype(float)
    order = np.argsort(confidence)
    return sum(
        len(b) / len(p) * abs(correct[b].mean() - confidence[b].mean())
        for b in np.array_split(order, n_bins)
        if len(b)
    )


def risk_coverage(uncertainty, errors):
    """Error rate among the most confident k cases, for k = 1..n (refer the rest to a clinician)."""
    order = np.argsort(uncertainty)
    n = len(errors)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(errors[order]) / np.arange(1, n + 1)
    return coverage, risk


def evaluate_predictions(p, y, uncertainty, threshold=0.5) -> dict:
    p, y, uncertainty = (np.asarray(a, dtype=float) for a in (p, y, uncertainty))
    y = y.astype(int)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    errors = (pred != y).astype(float)
    coverage, risk = risk_coverage(uncertainty, errors)
    eps = 1e-7

    return {
        # discrimination
        "auroc": roc_auc_score(y, p),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "accuracy": 1 - errors.mean(),
        "threshold": threshold,
        # calibration
        "ece": calibration_error(p, y),
        "brier": np.mean((p - y) ** 2),
        "nll": -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)),
        # uncertainty quality
        "aurc": risk.mean(),                                          # lower is better
        "error_auroc": roc_auc_score(errors, uncertainty) if 0 < errors.sum() < len(errors) else float("nan"),
        "risk_at_90_coverage": risk[int(0.9 * len(risk)) - 1],
    }


def bootstrap_ci(metric_fn, y, *arrays, n_boot=1000, alpha=0.05, seed=0):
    """Percentile CI by resampling images, e.g. bootstrap_ci(roc_auc_score, y, p).
    The labels come first so resamples containing a single class can be skipped."""
    rng = np.random.default_rng(seed)
    y, arrays = np.asarray(y), [np.asarray(a) for a in arrays]
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(metric_fn(y[idx], *(a[idx] for a in arrays)))
    return tuple(np.quantile(stats, [alpha / 2, 1 - alpha / 2]))
