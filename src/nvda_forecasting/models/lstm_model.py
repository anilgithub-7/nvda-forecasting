"""An LSTM over a window of stationary features.

Deliberately small. The sample is a few thousand rows of a single series with
a very low signal-to-noise ratio; a larger network memorises the training
window and does no better out of sample. If a two-layer, 48-unit LSTM cannot
beat "no change", a bigger one is not the missing piece.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class _Net(nn.Module):
    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def make_windows(X: np.ndarray, y: np.ndarray, size: int):
    """Stack ``size`` consecutive rows into each sample, aligned to y[i]."""
    xs, ys = [], []
    for i in range(size, len(X) + 1):
        xs.append(X[i - size:i])
        ys.append(y[i - 1])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


class LSTMForecaster:
    name = "LSTM"

    def __init__(self, window: int = 20, hidden: int = 48, layers: int = 2,
                 dropout: float = 0.2, epochs: int = 40, lr: float = 1e-3,
                 batch: int = 64, seed: int = 42):
        self.window, self.hidden, self.layers = window, hidden, layers
        self.dropout, self.epochs, self.lr, self.batch = dropout, epochs, lr, batch
        self.seed = seed
        self.net: _Net | None = None
        self._tail: np.ndarray | None = None

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        Xw, yw = make_windows(np.asarray(X), np.asarray(y), self.window)
        self.net = _Net(Xw.shape[2], self.hidden, self.layers, self.dropout)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        Xt, yt = torch.from_numpy(Xw), torch.from_numpy(yw)
        n = len(Xt)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n)       # batch order only; time order intact
            for i in range(0, n, self.batch):
                idx = perm[i:i + self.batch]
                opt.zero_grad()
                loss_fn(self.net(Xt[idx]), yt[idx]).backward()
                opt.step()
        # The last window-1 training rows are needed to predict the first test
        # row, because a window straddles the boundary. They are *features*
        # from the training period, never labels, so this is not leakage.
        self._tail = np.asarray(X)[-(self.window - 1):] if self.window > 1 else np.empty((0, np.asarray(X).shape[1]))
        return self

    def predict(self, X):
        assert self.net is not None, "fit before predict"
        X = np.asarray(X)
        joined = np.vstack([self._tail, X]) if len(self._tail) else X
        Xw, _ = make_windows(joined, np.zeros(len(joined)), self.window)
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.from_numpy(Xw)).numpy()
        return out[-len(X):]
