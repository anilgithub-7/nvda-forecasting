"""Prophet, used on the target it was actually designed for.

Prophet models a series as trend + seasonality + holidays. That is a good
description of web traffic, retail demand or electricity load, and a poor one
of a stock price, which has **no weekly or yearly seasonality** to find and a
trend that reverses without notice.

It is included precisely because that mismatch is worth measuring rather than
asserted. It also has to be run on the **price**, not the return: fitting
trend-plus-seasonality to a near-white-noise return series is not a fair use
of it, and the resulting numbers would say more about the misuse than the tool.

So this is scored on price against persistence, and the LSTM is scored on
returns against no-change, and the README reports them as the two different
questions they are.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

# cmdstanpy logs a block of compiler chatter per fit; this is a benchmark with
# many fits, and the output is unreadable otherwise.
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)
os.environ.setdefault("PROPHET_NO_PLOTLY", "1")


class ProphetForecaster:
    """Fits on a price history and forecasts the next ``horizon`` closes."""

    name = "Prophet"

    def __init__(self, horizon: int = 1, weekly: bool = False, yearly: bool = False):
        self.horizon = horizon
        self.weekly = weekly
        self.yearly = yearly
        self.model = None
        self._history: pd.DataFrame | None = None

    def fit(self, dates, prices):
        from prophet import Prophet

        self._history = pd.DataFrame({
            "ds": pd.to_datetime(dates).tz_localize(None),
            "y": np.asarray(prices, dtype=float),
        })
        self.model = Prophet(
            daily_seasonality=False,
            weekly_seasonality=self.weekly,
            yearly_seasonality=self.yearly,
        )
        self.model.fit(self._history)
        return self

    def predict(self, dates):
        """One forecast per requested date, from the single fitted history.

        This is Prophet used as intended: fit once, forecast forward. Refitting
        it for every test day would be a different -- and far slower --
        experiment, and the README says which one was run.
        """
        assert self.model is not None, "fit before predict"
        future = pd.DataFrame({"ds": pd.to_datetime(dates).tz_localize(None)})
        forecast = self.model.predict(future)
        return forecast["yhat"].to_numpy()
