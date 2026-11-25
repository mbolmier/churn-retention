"""Metrics for a churn score on one cutoff (decision D-018).

Ranking metrics take any score (higher = more likely to churn); calibration metrics
need probabilities.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

TOP_FRACTION = 0.10


def top_k_mask(score: np.ndarray, fraction: float = TOP_FRACTION) -> np.ndarray:
    """The ceil(fraction * n) highest scores (ties broken by row order, stable)."""
    score = np.asarray(score, dtype=float)
    k = int(np.ceil(fraction * len(score)))
    order = np.argsort(-score, kind="stable")
    mask = np.zeros(len(score), dtype=bool)
    mask[order[:k]] = True
    return mask


def precision_at(y: np.ndarray, score: np.ndarray, fraction: float = TOP_FRACTION) -> float:
    """Churn rate among the customers with the highest scores."""
    return float(np.asarray(y)[top_k_mask(score, fraction)].mean())


def lift_at(y: np.ndarray, score: np.ndarray, fraction: float = TOP_FRACTION) -> float:
    """How many times more churners the top group holds than a random pick."""
    return precision_at(y, score, fraction) / float(np.mean(y))


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    y = np.asarray(y)
    return {
        "n": len(y),
        "churn_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "precision_top10": precision_at(y, score),
        "lift_top10": lift_at(y, score),
    }


def calibration_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    return {
        "brier": float(brier_score_loss(y, proba)),
        "mean_predicted": float(np.mean(proba)),
        "observed_rate": float(np.mean(y)),
    }


def threshold_metrics(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(proba) >= threshold
    true_pos = (flagged & y).sum()
    return {
        "threshold": threshold,
        "share_flagged": float(flagged.mean()),
        "precision": float(true_pos / flagged.sum()) if flagged.any() else float("nan"),
        "recall": float(true_pos / y.sum()) if y.any() else float("nan"),
    }


def calibration_table(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed churn rate per decile of predicted probability."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(proba)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), n_bins, labels=False) + 1
    return (
        frame.groupby("bin")
        .agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
        .reset_index()
    )


def segment_metrics(
    y: np.ndarray, score: np.ndarray, segment: np.ndarray, labels: dict
) -> pd.DataFrame:
    """Ranking metrics computed separately inside each segment (top 10 % of the segment)."""
    y, score, segment = np.asarray(y), np.asarray(score), np.asarray(segment)
    rows = []
    for value, name in labels.items():
        inside = segment == value
        rows.append({"segment": name, **ranking_metrics(y[inside], score[inside])})
    return pd.DataFrame(rows)


def paired_bootstrap(
    y: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric=average_precision_score,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Difference metric(a) - metric(b) on the same customers, with a 95 % bootstrap interval.

    Customers are resampled with replacement and both scores are evaluated on the same
    resample, so the interval reflects how much the gap depends on who is in the test.
    """
    y, score_a, score_b = np.asarray(y), np.asarray(score_a), np.asarray(score_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(metric(y[idx], score_a[idx]) - metric(y[idx], score_b[idx]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(metric(y, score_a) - metric(y, score_b)), "low": low, "high": high}
