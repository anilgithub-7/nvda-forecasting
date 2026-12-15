import numpy as np

from nvda_forecasting import metrics


def test_perfect_prediction_has_zero_error():
    y = np.array([0.01, -0.02, 0.0])
    assert metrics.mae(y, y) == 0.0
    assert metrics.rmse(y, y) == 0.0


def test_directional_accuracy_counts_signs():
    truth = np.array([0.01, -0.01, 0.02, -0.02])
    pred = np.array([0.5, -0.5, -0.5, 0.5])
    assert metrics.directional_accuracy(truth, pred) == 0.5


def test_majority_class_is_the_commoner_direction():
    assert metrics.majority_class_rate(np.array([1, 1, 1, -1])) == 0.75
    assert metrics.majority_class_rate(np.array([-1, -1, -1, 1])) == 0.75


def test_skill_score_is_positive_only_when_better_than_baseline():
    assert metrics.skill_score(0.5, 1.0) == 0.5
    assert metrics.skill_score(1.0, 1.0) == 0.0
    assert metrics.skill_score(2.0, 1.0) == -1.0


def test_skill_score_against_a_perfect_baseline_is_not_a_number():
    assert np.isnan(metrics.skill_score(0.1, 0.0))


def test_last_return_baseline_declares_it_needs_unscaled_features():
    """Handed standardised input it emits ~N(0,1) where a ~0.02 return goes,
    and scores an MAE 38x the baseline's -- a unit error that reads as a
    broken model."""
    from nvda_forecasting.models.baselines import (
        DriftReturn, LastReturn, NaiveZeroReturn,
    )
    assert LastReturn.wants_raw is True
    assert NaiveZeroReturn.wants_raw is False
    assert DriftReturn.wants_raw is False
