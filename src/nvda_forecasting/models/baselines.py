"""The baselines. These are the point of the project, not a formality.

Each is trivial, and each is hard to beat on daily equity data. A forecasting
project that does not report them is not reporting a result.
"""

from __future__ import annotations

import numpy as np


class NaiveZeroReturn:
    """Predict that tomorrow's return is zero -- that is, no change.

    For a return target this is the baseline to beat. It is also, in price
    terms, exactly persistence: tomorrow's price equals today's.
    """

    name = "naive (no change)"
    wants_raw = False

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


class DriftReturn:
    """Predict the mean return seen in training.

    Captures the one genuinely exploitable fact about a rising stock -- that it
    rose -- without pretending to time anything. It is the baseline that
    exposes a model which has only learned "NVDA goes up".
    """

    name = "drift (train mean)"
    wants_raw = False

    def __init__(self) -> None:
        self.mu = 0.0

    def fit(self, X, y):
        self.mu = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mu)


class LastReturn:
    """Predict that tomorrow's return equals today's -- momentum at lag 1.

    Included because it is what a model fed recent returns will tend to learn,
    so it is worth knowing what that alone is worth.

    ``wants_raw`` matters: this baseline reads a feature column and returns it
    *as a return*, so it must be handed unstandardised features. Given scaled
    input it emits numbers around N(0, 1) where a return of ~0.02 belongs, and
    scores an MAE of 0.77 against the baseline's 0.02 -- which reads as a
    catastrophically bad model rather than as the unit error it is.
    """

    name = "last return"
    wants_raw = True

    def __init__(self, column: int = 0) -> None:
        self.column = column

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X)[:, self.column]
