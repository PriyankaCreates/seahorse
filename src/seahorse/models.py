"""The 'neocortex': the slow, parametric learner that replay trains."""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """784-256-256-10 ReLU network, the usual backbone for MNIST continual-learning benchmarks."""

    def __init__(self, n_in=784, hidden=256, n_out=10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x.reshape(len(x), -1))


class RowLSTM(nn.Module):
    """Reads a 28x28 image one row per time step (sequential MNIST) and classifies from the last state."""

    def __init__(self, n_in=28, hidden=128, n_out=10):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def make_model(input_kind: str, n_classes: int = 10) -> nn.Module:
    return MLP(n_out=n_classes) if input_kind == "flat" else RowLSTM(n_out=n_classes)
