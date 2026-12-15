"""The window logic, which is where an LSTM quietly leaks."""

import numpy as np

from nvda_forecasting.models.lstm_model import LSTMForecaster, make_windows


def test_windows_align_to_the_last_row_of_each_window():
    X = np.arange(20).reshape(10, 2).astype(float)
    y = np.arange(10).astype(float)
    Xw, yw = make_windows(X, y, 3)
    assert Xw.shape == (8, 3, 2)
    # The label for a window is the label of its final row, not its first.
    assert yw[0] == y[2]
    assert yw[-1] == y[-1]


def test_predict_returns_one_value_per_test_row():
    rng = np.random.default_rng(0)
    Xtr, ytr = rng.normal(size=(200, 4)), rng.normal(size=200) * 0.01
    Xte = rng.normal(size=(30, 4))
    model = LSTMForecaster(window=5, hidden=8, layers=1, epochs=2).fit(Xtr, ytr)
    assert model.predict(Xte).shape == (30,)


def test_prediction_uses_training_features_not_training_labels():
    """A window straddling the fold boundary needs the previous rows' features.
    Carrying their labels across would be leakage; carrying features is not."""
    rng = np.random.default_rng(1)
    Xtr, ytr = rng.normal(size=(120, 3)), rng.normal(size=120) * 0.01
    model = LSTMForecaster(window=7, hidden=8, layers=1, epochs=1).fit(Xtr, ytr)
    assert model._tail.shape == (6, 3)
    assert np.allclose(model._tail, Xtr[-6:])
