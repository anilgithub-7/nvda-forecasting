"""Metrics, and the baselines they only mean something against.

An RMSE on a price series is not a result. NVDA ranged from under a dollar to
over two hundred across this sample, so "an error of a few dollars" says
nothing without the number that predicting *no change at all* would have
scored. Every function here is designed to be reported next to that.
"""

from __future__ import annotations

import numpy as np


def mae(truth, pred) -> float:
    return float(np.mean(np.abs(np.asarray(truth) - np.asarray(pred))))


def rmse(truth, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(truth) - np.asarray(pred)) ** 2)))


def directional_accuracy(truth_return, pred_return) -> float:
    """Fraction of days where the predicted sign matched the realised sign.

    Compared against the majority class, not against 0.5: in a period when a
    stock mostly rose, always saying "up" is a strong baseline and beating 0.5
    means nothing.
    """
    t = np.asarray(truth_return)
    p = np.asarray(pred_return)
    return float(((t > 0) == (p > 0)).mean())


def majority_class_rate(truth_return) -> float:
    up = (np.asarray(truth_return) > 0).mean()
    return float(max(up, 1 - up))


def skill_score(model_error: float, baseline_error: float) -> float:
    """1 - model/baseline. Positive means better than the baseline.

    Reported because a ratio is harder to misread than two absolute numbers
    side by side.
    """
    if baseline_error == 0:
        return float("nan")
    return float(1.0 - model_error / baseline_error)
