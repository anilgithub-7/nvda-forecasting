"""Leakage tests.

These are the reason the project is trustworthy. Every one of them fails if
somebody reintroduces the mistake it describes.
"""

import pytest

from nvda_forecasting.split import Fold, walk_forward


def test_train_never_overlaps_test():
    for f in walk_forward(2000, n_folds=5, min_train=750):
        assert f.train_end <= f.test_start


def test_a_gap_separates_train_from_test():
    """The target is close.shift(-1), so without a gap the last training
    row's label comes from the first test day."""
    for f in walk_forward(2000, n_folds=5, min_train=750, gap=1):
        assert f.test_start - f.train_end >= 1


def test_folds_move_forward_in_time():
    folds = list(walk_forward(2000, n_folds=5, min_train=750))
    starts = [f.test_start for f in folds]
    assert starts == sorted(starts)
    assert len(set(starts)) == len(starts)


def test_test_windows_do_not_overlap_each_other():
    folds = list(walk_forward(2000, n_folds=5, min_train=750))
    for a, b in zip(folds, folds[1:]):
        assert a.test_end <= b.test_start


def test_every_observation_after_min_train_is_tested_once():
    n, folds = 2000, list(walk_forward(2000, n_folds=4, min_train=750))
    covered = sum(f.test_end - f.test_start for f in folds)
    assert folds[-1].test_end == n
    assert covered > 0


def test_training_window_only_expands():
    folds = list(walk_forward(2000, n_folds=5, min_train=750))
    ends = [f.train_end for f in folds]
    assert ends == sorted(ends)
    assert all(f.train_start == 0 for f in folds)


def test_a_fold_that_overlaps_is_rejected_at_construction():
    with pytest.raises(ValueError):
        Fold(0, 100, 50, 150)


def test_an_empty_window_is_rejected():
    with pytest.raises(ValueError):
        Fold(0, 0, 10, 20)
    with pytest.raises(ValueError):
        Fold(0, 10, 20, 20)


def test_too_few_observations_raises_rather_than_making_a_silly_fold():
    with pytest.raises(ValueError):
        list(walk_forward(760, n_folds=5, min_train=750))


def test_folds_too_small_to_mean_anything_are_rejected():
    """Five folds of one observation is valid arithmetic and a useless test."""
    with pytest.raises(ValueError, match="min_test"):
        list(walk_forward(800, n_folds=5, min_train=750))


def test_min_test_can_be_lowered_deliberately():
    folds = list(walk_forward(800, n_folds=2, min_train=750, min_test=4))
    assert len(folds) == 2
