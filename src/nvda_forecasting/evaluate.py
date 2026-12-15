"""The benchmark.

Two questions, kept apart because conflating them is how price-prediction
projects come to look successful:

1. **Return task** -- can anything beat predicting no change? Scored by MAE on
   the return and by directional accuracy against the majority class.
2. **Price task** -- can Prophet beat persistence? Scored by RMSE in dollars.

Scalers are fitted inside each fold, on the training window only. Fitting one
on the whole series leaks the test period's range into training, which is
quiet, easy to do, and inflates everything downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from nvda_forecasting import metrics
from nvda_forecasting.data import Dataset
from nvda_forecasting.models.baselines import DriftReturn, LastReturn, NaiveZeroReturn
from nvda_forecasting.models.lstm_model import LSTMForecaster
from nvda_forecasting.split import walk_forward


@dataclass
class Row:
    model: str
    task: str
    mae: float = float("nan")
    rmse: float = float("nan")
    directional: float = float("nan")
    skill_vs_baseline: float = float("nan")
    notes: str = ""


@dataclass
class Report:
    rows: list[Row] = field(default_factory=list)
    majority: float = float("nan")
    n_folds: int = 0
    n_test: int = 0

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.__dict__ for r in self.rows])


def run_return_task(ds: Dataset, *, n_folds: int = 5, min_train: int = 750,
                    epochs: int = 40) -> tuple[list[Row], float, int]:
    X_all, y_all = ds.X, ds.y_return
    folds = list(walk_forward(len(ds), n_folds=n_folds, min_train=min_train))

    builders = {
        NaiveZeroReturn.name: NaiveZeroReturn,
        DriftReturn.name: DriftReturn,
        LastReturn.name: LastReturn,
        LSTMForecaster.name: lambda: LSTMForecaster(epochs=epochs),
    }
    preds: dict[str, list[np.ndarray]] = {k: [] for k in builders}
    truths: list[np.ndarray] = []

    for fold in folds:
        Xtr, Xte = X_all[fold.train_slice], X_all[fold.test_slice]
        ytr, yte = y_all[fold.train_slice], y_all[fold.test_slice]

        scaler = StandardScaler().fit(Xtr)          # training window only
        Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

        truths.append(yte)
        for name, build in builders.items():
            model = build()
            # A baseline that reads a feature column and returns it as a
            # return needs unstandardised input; everything learned needs the
            # scaled version. Getting this backwards makes a sane baseline look
            # broken.
            if getattr(model, "wants_raw", False):
                model.fit(Xtr, ytr)
                preds[name].append(model.predict(Xte))
            else:
                model.fit(Xtr_s, ytr)
                preds[name].append(model.predict(Xte_s))

    truth = np.concatenate(truths)
    majority = metrics.majority_class_rate(truth)
    base_mae = metrics.mae(truth, np.concatenate(preds[NaiveZeroReturn.name]))

    rows = []
    for name in builders:
        p = np.concatenate(preds[name])
        rows.append(Row(
            model=name,
            task="return",
            mae=metrics.mae(truth, p),
            rmse=metrics.rmse(truth, p),
            directional=metrics.directional_accuracy(truth, p),
            skill_vs_baseline=metrics.skill_score(metrics.mae(truth, p), base_mae),
        ))
    return rows, majority, len(truth)


def run_price_task(ds: Dataset, *, n_folds: int = 5, min_train: int = 750) -> list[Row]:
    """Prophet against persistence, in dollars."""
    from nvda_forecasting.models.prophet_model import ProphetForecaster

    dates = ds.frame.index
    close = ds.close
    y_price = ds.y_price
    folds = list(walk_forward(len(ds), n_folds=n_folds, min_train=min_train))

    prophet_pred, persist_pred, truths = [], [], []
    for fold in folds:
        model = ProphetForecaster().fit(dates[fold.train_slice], close[fold.train_slice])
        prophet_pred.append(model.predict(dates[fold.test_slice]))
        # Persistence: tomorrow's price is today's.
        persist_pred.append(close[fold.test_slice])
        truths.append(y_price[fold.test_slice])

    truth = np.concatenate(truths)
    p_prophet = np.concatenate(prophet_pred)
    p_persist = np.concatenate(persist_pred)
    base_rmse = metrics.rmse(truth, p_persist)

    return [
        Row(model="persistence", task="price", mae=metrics.mae(truth, p_persist),
            rmse=base_rmse, skill_vs_baseline=0.0,
            notes="tomorrow's price = today's"),
        Row(model="Prophet", task="price", mae=metrics.mae(truth, p_prophet),
            rmse=metrics.rmse(truth, p_prophet),
            skill_vs_baseline=metrics.skill_score(metrics.rmse(truth, p_prophet), base_rmse),
            notes="fit per fold, forecast forward"),
    ]


def run(ds: Dataset, *, n_folds: int = 5, min_train: int = 750, epochs: int = 40,
        with_prophet: bool = True) -> Report:
    rows, majority, n_test = run_return_task(
        ds, n_folds=n_folds, min_train=min_train, epochs=epochs
    )
    if with_prophet:
        rows += run_price_task(ds, n_folds=n_folds, min_train=min_train)
    return Report(rows=rows, majority=majority, n_folds=n_folds, n_test=n_test)
