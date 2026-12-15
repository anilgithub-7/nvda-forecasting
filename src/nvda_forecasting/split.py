"""Walk-forward splits.

A single train/test split can flatter or punish a model by accident of where
the cut lands. Walk-forward retrains as the window advances, which is both
closer to how a model would actually be used and harder to fool.

``shuffle=True`` on a time series is the error these functions exist to make
impossible. It puts tomorrow in the training set and yesterday in the test
set, so the model interpolates rather than forecasts and every metric that
follows is meaningless.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class Fold:
    train_start: int
    train_end: int      # exclusive
    test_start: int
    test_end: int       # exclusive

    @property
    def train_slice(self) -> slice:
        return slice(self.train_start, self.train_end)

    @property
    def test_slice(self) -> slice:
        return slice(self.test_start, self.test_end)

    def __post_init__(self) -> None:
        if self.train_end > self.test_start:
            raise ValueError("train window overlaps the test window")
        if self.train_start >= self.train_end:
            raise ValueError("empty train window")
        if self.test_start >= self.test_end:
            raise ValueError("empty test window")


def walk_forward(
    n: int, *, n_folds: int = 5, min_train: int = 750, gap: int = 1,
    min_test: int = 20,
) -> Iterator[Fold]:
    """Expanding-window folds over ``n`` chronological observations.

    ``gap`` leaves that many observations between train and test. One is
    correct here and not cosmetic: the target is ``close.shift(-1)``, so the
    final training row's label is drawn from the first test day. Without the
    gap, one label crosses the boundary -- a single row of leakage, which is
    still leakage.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be at least 1")
    usable = n - min_train - gap
    if usable < n_folds:
        raise ValueError(
            f"{n} observations cannot make {n_folds} folds with "
            f"min_train={min_train} and gap={gap}"
        )
    test_size = usable // n_folds
    if test_size < min_test:
        # Five folds of one observation each is arithmetically valid and
        # useless: every metric becomes a coin flip on a single day. It is
        # also how a misconfigured run looks, so it stops here rather than
        # producing a table that invites a conclusion.
        raise ValueError(
            f"{n} observations give folds of {test_size} test rows; "
            f"min_test is {min_test}. Use fewer folds or a shorter min_train."
        )
    for k in range(n_folds):
        train_end = min_train + k * test_size
        test_start = train_end + gap
        test_end = test_start + test_size if k < n_folds - 1 else n
        yield Fold(0, train_end, test_start, test_end)
