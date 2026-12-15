# What the first pass got wrong

The original work on this data is in `kunsaang/Nvidia_dataset_training`
(`master` branch): `main1.py` and `Analysis.ipynb`, with EDA, a Random Forest,
an XGBoost regressor and several linear models over ~6,500 rows of NVDA daily
data.

The EDA is sound. The modelling has four faults, and every one of them is the
kind that produces a *better-looking* number, which is why they are worth
writing down.

## 1. R² = 0.9997 — the model was reading the answer off its inputs

```python
X = df[['Open', 'High', 'Low', 'Volume', 'Price Range',
        'Daily Return', '7-Day Moving Avg', '30-Day Moving Avg']]
Y = df['Close']
```

The target is the **same day's** close, and `High` and `Low` are that same
day's high and low. By definition `Low ≤ Close ≤ High`, so the answer is
bracketed by two of the features. `Price Range` is `High - Low`, so it carries
the bracket too.

This is not forecasting. It is interpolation inside a two-dollar window, and
an R² of 0.9997 is arithmetic rather than learning.

## 2. `shuffle=True` on a time series

```python
train_test_split(X, Y, test_size=0.2, random_state=42, shuffle=True)
```

Shuffling puts tomorrow in the training set and yesterday in the test set. The
model interpolates between days it has already seen. On a smooth, strongly
autocorrelated series this inflates every metric that follows.

A later cell switched to `shuffle=False`, which is correct — but the
`shuffle=True` result is the one that got printed first and looks best.

## 3. R² = 0.9977 — persistence wearing a model's clothes

```python
df['Target'] = df['Close'].shift(-1)
X = df.drop(columns=['Target']).select_dtypes(include=['number'])
```

`drop(columns=['Target'])` removes the target but leaves **`Close`** in the
features. So the model predicts tomorrow's close from today's close. That is
the naive persistence baseline, and on a price series it scores ~0.99 R² on its
own. The model added nothing; the number came from the leak.

The fix is not to drop one more column. It is to make the target a **return**,
which is what the final cells of the notebook do.

## 4. `df.dropna()` is a no-op

```python
df.dropna()          # returns a copy; df is unchanged
```

It appears four times, never assigned and never with `inplace=True`. The NaNs
created by the rolling windows survive it. Later cells paper over them with a
`SimpleImputer(strategy='median')`, which fills a rolling-window warm-up with
the median of the series — a value that was never observed at that point in
time.

`df = df.dropna()` is the whole fix.

## What the notebook already got right

The last two cells are the good ones, and they reach the same conclusion this
repository does:

```
Model MAE (% return):  2.879%
Naive 0% MAE:          2.513%
Up/Down Direction Acc: 50.31%
```

Stationary percentage features, a chronological split, and a comparison against
predicting no change — showing the model **losing to the naive baseline** and
landing on a coin flip for direction.

That result was already there. It just was not the headline, and the leaky
R² = 0.9997 was.

## Two more things worth fixing in that repository

- **The default branch is `main`, and `main` contains only a README.** All the
  code is on `master`. Anyone opening the repository sees a one-line README and
  concludes there is nothing there.
- **It is on a second account.** `kunsaang` rather than `anilgithub-7`, which is
  where the CV, the portfolio and the profile README all point.
