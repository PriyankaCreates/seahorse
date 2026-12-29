"""Datasets and continual-learning benchmarks.

MNIST and Fashion-MNIST are read straight from the original gzipped IDX files, so the
only dependency is numpy. Every benchmark is a list of ``Task`` objects that share one
10-way output head (class-incremental or domain-incremental, never task-incremental).
"""
from __future__ import annotations

import gzip
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(os.environ.get("SEAHORSE_DATA", Path(__file__).resolve().parents[2] / "data"))

FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}


def read_idx(path: Path) -> np.ndarray:
    """Read a gzipped IDX file (the MNIST format) into a numpy array."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load_images(name: str, root: Path | None = None):
    """Return (train_x, train_y, test_x, test_y); images as float32 in [0, 1], shape (N, 28, 28)."""
    root = Path(root or DATA_DIR) / name
    arr = {k: read_idx(root / v) for k, v in FILES.items()}
    tx = torch.from_numpy(arr["train_x"].astype(np.float32) / 255.0)
    vx = torch.from_numpy(arr["test_x"].astype(np.float32) / 255.0)
    return tx, torch.from_numpy(arr["train_y"].astype(np.int64)), vx, torch.from_numpy(arr["test_y"].astype(np.int64))


def synthetic_images(n_train: int = 3000, n_test: int = 1000, seed: int = 0):
    """Ten easy, distinct 28x28 prototypes plus noise. Used by tests and the dry run."""
    g = torch.Generator().manual_seed(seed)
    protos = (torch.rand(10, 28, 28, generator=g) > 0.7).float()

    def draw(n):
        y = torch.randint(0, 10, (n,), generator=g)
        x = (protos[y] * 0.8 + 0.3 * torch.rand(n, 28, 28, generator=g)).clamp(0, 1)
        return x, y

    tx, ty = draw(n_train)
    vx, vy = draw(n_test)
    return tx, ty, vx, vy


@dataclass
class Task:
    name: str
    train_x: torch.Tensor
    train_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    classes: tuple


@dataclass
class Benchmark:
    name: str
    tasks: list
    scenario: str            # "class-il" or "domain-il"
    input_kind: str          # "flat" (MLP) or "rows" (28-step sequence for an RNN)
    n_classes: int = 10


def train_val_split(x, y, val_frac: float, seed: int):
    g = torch.Generator().manual_seed(10_000 + seed)
    idx = torch.randperm(len(y), generator=g)
    n_val = int(round(val_frac * len(y)))
    return x[idx[n_val:]], y[idx[n_val:]], x[idx[:n_val]], y[idx[:n_val]]


def _images(dataset: str, validation: bool, seed: int, root=None):
    if dataset == "synthetic":
        tx, ty, vx, vy = synthetic_images(seed=seed)
    else:
        tx, ty, vx, vy = load_images(dataset, root)
    if validation:  # tuning never touches the test set: hold out 10% of the training set
        tx, ty, vx, vy = train_val_split(tx, ty, 0.1, seed)
    return tx, ty, vx, vy


def split_benchmark(dataset="mnist", input_kind="flat", label_noise=0.0, validation=False, seed=0, root=None):
    """Five tasks of two classes each ({0,1}, {2,3}, ...), one shared 10-way head (class-incremental).

    ``label_noise`` flips that fraction of *training* labels to the other class of the same task.
    Test labels are always clean.
    """
    tx, ty, vx, vy = _images(dataset, validation, seed, root)
    g = torch.Generator().manual_seed(20_000 + seed)
    tasks = []
    for t in range(5):
        cls = (2 * t, 2 * t + 1)
        m = (ty == cls[0]) | (ty == cls[1])
        mv = (vy == cls[0]) | (vy == cls[1])
        y = ty[m].clone()
        if label_noise > 0:
            flip = torch.rand(len(y), generator=g) < label_noise
            y[flip] = cls[0] + cls[1] - y[flip]
        tasks.append(Task(f"{cls[0]}/{cls[1]}", _shape(tx[m], input_kind), y, _shape(vx[mv], input_kind), vy[mv], cls))
    tag = f"split-{dataset}" + ("-rows" if input_kind == "rows" else "") + (f"-noise{int(label_noise * 100)}" if label_noise else "")
    return Benchmark(tag, tasks, "class-il", input_kind)


def permuted_benchmark(dataset="mnist", n_tasks=10, n_train=10_000, validation=False, seed=0, root=None):
    """Each task applies a fixed random pixel permutation to every image (domain-incremental).

    Task 0 is the identity permutation. Permutations are fixed for the benchmark (seed 0),
    so every training seed sees the same tasks; training seeds change order and init.
    """
    tx, ty, vx, vy = _images(dataset, validation, seed, root)
    g = torch.Generator().manual_seed(0)
    gs = torch.Generator().manual_seed(30_000 + seed)
    tasks = []
    for t in range(n_tasks):
        perm = torch.arange(784) if t == 0 else torch.randperm(784, generator=g)
        sub = torch.randperm(len(ty), generator=gs)[:n_train]
        x = tx[sub].reshape(-1, 784)[:, perm]
        xv = vx.reshape(-1, 784)[:, perm]
        tasks.append(Task(f"perm{t}", x, ty[sub], xv, vy, tuple(range(10))))
    return Benchmark(f"permuted-{dataset}", tasks, "domain-il", "flat")


def _shape(x, input_kind):
    return x.reshape(len(x), 784) if input_kind == "flat" else x.reshape(len(x), 28, 28)


def make_benchmark(name: str, validation=False, seed=0, root=None) -> Benchmark:
    """Benchmarks by name: split-mnist, split-fashion, split-mnist-rows, split-mnist-noiseNN (NN% label noise),
    permuted-mnist, and the same names with a ``synthetic`` dataset for fast dry runs."""
    dataset = "synthetic" if name.endswith(":synthetic") else None
    base = name.split(":")[0]
    if base == "split-mnist":
        return split_benchmark(dataset or "mnist", validation=validation, seed=seed, root=root)
    if base == "split-fashion":
        return split_benchmark(dataset or "fashion", validation=validation, seed=seed, root=root)
    if base == "split-mnist-rows":
        return split_benchmark(dataset or "mnist", input_kind="rows", validation=validation, seed=seed, root=root)
    if base.startswith("split-mnist-noise"):
        noise = int(base.removeprefix("split-mnist-noise")) / 100
        return split_benchmark(dataset or "mnist", label_noise=noise, validation=validation, seed=seed, root=root)
    if base == "permuted-mnist":
        if dataset:
            return permuted_benchmark(dataset, n_tasks=4, n_train=2000, validation=validation, seed=seed, root=root)
        return permuted_benchmark("mnist", validation=validation, seed=seed, root=root)
    raise ValueError(f"unknown benchmark {name}")
