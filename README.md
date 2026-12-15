# nvda-forecasting

A forecasting benchmark on NVDA, built to answer one question honestly:
**does any of this beat doing nothing?**

It compares an LSTM and Prophet against the baselines that most
price-prediction projects omit. Both lose. That is the result, and the
repository exists to show it reproducibly rather than to claim otherwise.

## Results

NVDA daily, 2010-03-16 to 2026-12-11. 4,213 usable rows after features.
Expanding-window walk-forward, 5 folds, 3,462 test observations. Scalers
fitted inside each fold. Seeded — `python scripts/run_benchmark.py`
reproduces this.

### Return task: can anything beat predicting no change?

| Model | MAE | RMSE | Directional | Skill vs baseline |
|---|---:|---:|---:|---:|
| naive (no change) | 0.0201 | 0.0294 | 0.464 | 0.000 |
| drift (train mean) | **0.0200** | 0.0294 | 0.529 | **+0.003** |
| last return | 0.0296 | 0.0433 | 0.489 | −0.472 |
| **LSTM** | 0.0210 | 0.0301 | 0.502 | **−0.047** |

**Always predict the commoner direction: 0.536.**

The LSTM is **4.7% worse than predicting no change**, and its directional
accuracy of 0.502 is *below* the 0.536 you get by always saying "up". Drift
beats the naive baseline by 0.3%, which is noise, not signal.

A note on the naive baseline's 0.464: a prediction of exactly zero has no
direction, so it scores the fraction of down days. It is reported for
completeness, not as a directional contender.

### Price task: can Prophet beat persistence?

| Model | MAE | RMSE | Skill vs baseline |
|---|---:|---:|---:|
| persistence (tomorrow = today) | **$0.87** | **$2.16** | 0.00 |
| Prophet | $22.32 | $45.77 | **−20.16** |

**Prophet is twenty-one times worse than assuming nothing changes.**

## Why these results, and why they are not a bug

### Price targets flatter a model; return targets expose it

Daily closing price is non-stationary and strongly autocorrelated. Tomorrow is
nearly always within a percent or two of today, so a model is rewarded for
learning to copy its most recent input. It can post an excellent R² while
containing no information about the market at all.

This is not hypothetical. An earlier pass at this data scored **R² = 0.9997**
predicting the close from the same day's `Open`, `High`, `Low` and `Volume`.
High and low *bound* the close by definition — the model was reading the answer
off its own inputs. A second pass scored **R² = 0.9977** predicting tomorrow's
close with today's close among the features, which is persistence wearing a
model's clothes.

Both are in `docs/what-went-wrong.md`, because they are the most instructive
part of the project.

### Prophet is the wrong tool, and this measures how wrong

Prophet decomposes a series into trend, seasonality and holiday effects. That
describes web traffic, retail demand or electricity load well. A stock price
has **no weekly or yearly seasonality to find**, and a trend that reverses
without notice — so Prophet extrapolates the trend it last saw and is punished
every time the market turns.

It is scored here on price, against persistence, which is the fairest possible
framing for it. It still loses by a factor of 21.

## What would actually be worth trying

Not a bigger LSTM. The honest next steps, in order:

1. **Forecast volatility instead of price.** Volatility clustering is one of
   the few robustly predictable properties of financial series — it is why
   GARCH has survived forty years. A HAR-RV model (three lagged averages and a
   linear regression) is a strong baseline that a model can genuinely beat.
   **This is the single best next move**, because it is the version of the
   problem where a positive result is possible.
2. **Add information that is not price.** Every feature here is a
   transformation of the same series. Earnings surprise, options positioning,
   filing sentiment or analyst revisions bring genuinely new signal; more
   moving averages do not.
3. **Predict something coarser.** Next-day direction is close to noise.
   Multi-day direction, or the sign of a 5-day move, is better posed.
4. **Account for costs.** Directional accuracy above 0.5 is not profit. Any
   strategy has to clear spread and commission first.

## Leakage rules, enforced by tests

The tests in `tests/test_split.py` are the reason the numbers are worth
reading. Each one fails if the mistake it describes comes back.

- **Chronological splits only.** `shuffle=True` on a time series puts tomorrow
  in the training set and yesterday in the test set. Every metric downstream
  is then meaningless.
- **A gap between train and test.** The target is `close.shift(-1)`, so
  without a gap the last training row's label is drawn from the first test
  day. One row of leakage is still leakage.
- **Scalers fitted inside the fold.** Fitting on the full series leaks the test
  period's range into training.
- **No raw price among the features.** A price level lets a model reproduce
  persistence while appearing to have learned something.
- **Folds too small to mean anything are rejected.** Five folds of one
  observation each is valid arithmetic and a useless test; it is also what a
  misconfigured run looks like.

## Running it

```bash
git clone https://github.com/anilgithub-7/nvda-forecasting
cd nvda-forecasting
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

PYTHONPATH=src python scripts/run_benchmark.py --folds 5 --epochs 30
PYTHONPATH=src python -m pytest tests/ -q
```

`--no-prophet` skips the price task, which is the slow half.

Data is downloaded, never committed. A CSV in git goes stale silently and
nobody notices the numbers have moved.

## Layout

```
src/nvda_forecasting/
  data.py              download, stationary features, both targets
  split.py             walk-forward folds; refuses to make a leaky one
  metrics.py           MAE, RMSE, directional accuracy, skill score
  evaluate.py          the harness; scales inside each fold
  models/
    baselines.py       no-change, drift, last-return
    lstm_model.py      small LSTM over a window of features
    prophet_model.py   Prophet on price, which is its fair framing
scripts/run_benchmark.py
results/benchmark.csv  committed, so the table above can be checked
tests/                 26 tests, most of them about leakage
docs/what-went-wrong.md
```

## Limits

- **One ticker.** NVDA rose enormously over this sample, which makes "always
  up" a strong baseline. The conclusion should be checked on a sideways or
  falling stock before being generalised.
- **One LSTM configuration**, lightly tuned. A different architecture might do
  better; nothing here suggests it would do *well*.
- **Prophet is fit once per fold** and forecasts forward, rather than being
  refit daily. Refitting daily is a different and much slower experiment.
- **No transaction costs, no slippage, no position sizing.** Nothing here is a
  strategy, and none of it is investment advice.

## Licence

MIT.
