"""Price data and stationary features.

The single most important decision in this module is what the *target* is.

Predicting tomorrow's closing **price** produces a model that looks excellent
and has learned nothing: price is non-stationary and strongly autocorrelated,
so copying today's value scores well on every error metric. Predicting
tomorrow's **return** removes that crutch and makes the difficulty visible.

Both are produced here so the comparison can be shown rather than asserted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TICKER = "NVDA"
START = "2010-01-01"


def download(ticker: str = TICKER, start: str = START, end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if raw.empty:
        raise RuntimeError(f"no data returned for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return raw


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = series.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stationary features only.

    Every column here is a ratio or a difference, never a price level. A raw
    price column lets a model latch onto the level and reproduce persistence
    while appearing to have learned something.

    ``high_low_pct`` uses the *same* day's high and low, which is legitimate
    only because the target is tomorrow. Using them to predict the same day's
    close -- as a first pass at this problem did -- is not prediction at all:
    high and low bound the close by definition, so the model reads the answer
    off its own inputs and scores an R-squared of 0.9997.
    """
    close = df["Close"]
    out = pd.DataFrame(index=df.index)

    out["return_1d"] = close.pct_change(1)
    out["return_5d"] = close.pct_change(5)
    out["return_21d"] = close.pct_change(21)
    out["high_low_pct"] = (df["High"] - df["Low"]) / close
    out["open_close_pct"] = (close - df["Open"]) / df["Open"]
    out["ma_10_ratio"] = close / close.rolling(10).mean() - 1
    out["ma_50_ratio"] = close / close.rolling(50).mean() - 1
    out["volatility_10d"] = out["return_1d"].rolling(10).std()
    out["volatility_21d"] = out["return_1d"].rolling(21).std()
    out["rsi_14"] = rsi(close) / 100.0
    out["volume_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean() - 1

    # Targets. Both are shifted -1: tomorrow, known only after today closes.
    out["target_return"] = close.pct_change().shift(-1)
    out["target_price"] = close.shift(-1)
    out["close"] = close              # kept for baselines, never a feature
    return out


FEATURES = [
    "return_1d", "return_5d", "return_21d", "high_low_pct", "open_close_pct",
    "ma_10_ratio", "ma_50_ratio", "volatility_10d", "volatility_21d",
    "rsi_14", "volume_ratio",
]


@dataclass(frozen=True)
class Dataset:
    frame: pd.DataFrame

    @property
    def X(self) -> np.ndarray:
        return self.frame[FEATURES].to_numpy(dtype=np.float64)

    @property
    def y_return(self) -> np.ndarray:
        return self.frame["target_return"].to_numpy(dtype=np.float64)

    @property
    def y_price(self) -> np.ndarray:
        return self.frame["target_price"].to_numpy(dtype=np.float64)

    @property
    def close(self) -> np.ndarray:
        return self.frame["close"].to_numpy(dtype=np.float64)

    def __len__(self) -> int:
        return len(self.frame)


def load(ticker: str = TICKER, start: str = START, end: str | None = None) -> Dataset:
    frame = build_features(download(ticker, start, end))
    # dropna must be *assigned*. `df.dropna()` on its own returns a copy and
    # changes nothing -- a silent no-op that leaves NaNs to be papered over by
    # an imputer later.
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    return Dataset(frame=frame)


if __name__ == "__main__":
    ds = load()
    print(f"{len(ds)} rows, {len(FEATURES)} features")
    print(ds.frame.tail(3).to_string())
