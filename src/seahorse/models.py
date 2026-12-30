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


class SmallCNN(nn.Module):
    """Four 3x3 conv layers (32-32-64-64 channels) with two max-pools, then 256 hidden units.
    About 0.6 M parameters: small enough for a single pass over CIFAR-10 on a CPU."""

    def __init__(self, n_out=10):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.ReLU()]

        self.features = nn.Sequential(*block(3, 32), *block(32, 32), nn.MaxPool2d(2),
                                      *block(32, 64), *block(64, 64), nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 8, 256), nn.ReLU(), nn.Linear(256, n_out))

    def forward(self, x):
        return self.head(self.features(x))


def make_model(input_kind: str, n_classes: int = 10) -> nn.Module:
    if input_kind == "flat":
        return MLP(n_out=n_classes)
    if input_kind == "image":
        return SmallCNN(n_out=n_classes)
    return RowLSTM(n_out=n_classes)
