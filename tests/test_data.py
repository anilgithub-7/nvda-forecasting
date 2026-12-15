"""Feature construction, and the two mistakes it exists to prevent."""

import numpy as np
import pandas as pd
import pytest

from nvda_forecasting.data import FEATURES, build_features, rsi


@pytest.fixture
def frame():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(0)
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, len(idx))), index=idx)
    return pd.DataFrame({
        "Open": close.shift(1).fillna(close.iloc[0]),
        "High": close + 1.0,
        "Low": close - 1.0,
        "Close": close,
        "Volume": rng.integers(1e6, 1e7, len(idx)),
    }, index=idx)


def test_no_feature_is_a_raw_price_level(frame):
    """A price column lets a model reproduce persistence while looking clever."""
    feats = build_features(frame)
    for name in FEATURES:
        series = feats[name].dropna()
        assert series.abs().max() < 50, (
            f"{name} looks like a price level, not a ratio"
        )


def test_the_target_is_tomorrow_not_today(frame):
    """Off-by-one here is the whole ballgame: aligning the target to the same
    day turns forecasting into reading the answer off the inputs."""
    feats = build_features(frame)
    close = frame["Close"]
    assert feats["target_price"].iloc[0] == pytest.approx(close.iloc[1])
    assert np.isnan(feats["target_price"].iloc[-1])


def test_target_return_matches_the_price_target(frame):
    feats = build_features(frame).dropna()
    implied = feats["target_price"] / feats["close"] - 1
    np.testing.assert_allclose(implied, feats["target_return"], rtol=1e-9)


def test_close_is_present_for_baselines_but_not_in_the_feature_list(frame):
    feats = build_features(frame)
    assert "close" in feats.columns
    assert "close" not in FEATURES


def test_rsi_stays_within_bounds(frame):
    values = rsi(frame["Close"]).dropna()
    assert values.min() >= 0
    assert values.max() <= 100


def test_features_contain_no_infinities(frame):
    feats = build_features(frame)[FEATURES]
    assert not np.isinf(feats.to_numpy(dtype=float)).any()
