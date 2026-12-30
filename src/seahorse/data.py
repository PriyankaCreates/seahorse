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
    train_clean_y: torch.Tensor | None = None  # true labels when train_y is noisy (analysis only)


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
        tasks.append(Task(f"{cls[0]}/{cls[1]}", _shape(tx[m], input_kind), y, _shape(vx[mv], input_kind), vy[mv], cls,
                          train_clean_y=ty[m].clone() if label_noise > 0 else None))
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


# ----------------------------------------------------------------------------- harder noise, longer streams
# Class-dependent noise: each class is mistaken only for one similar class (Patrini et al., 2017 style).
SIMILAR = {
    "mnist": {2: 7, 7: 1, 3: 8, 5: 6, 6: 5},
    "fashion": {0: 6, 6: 0, 2: 4, 4: 2, 7: 9, 9: 7},  # T-shirt/shirt, pullover/coat, sneaker/ankle boot
}


def asymmetric_benchmark(dataset="fashion", rate=0.3, validation=False, seed=0, root=None):
    """Split benchmark where a share ``rate`` of each listed class is relabelled as its similar class.

    As with CIFAR-10N, each task holds the images whose *given* label is in its class pair, so a
    mislabelled image can sit in another task. Test labels are clean.
    """
    tx, ty, vx, vy = _images(dataset, validation, seed, root)
    g = torch.Generator().manual_seed(40_000 + seed)
    y = ty.clone()
    for src, dst in SIMILAR[dataset].items():
        idx = torch.nonzero(ty == src).flatten()
        flip = idx[torch.rand(len(idx), generator=g) < rate]
        y[flip] = dst
    tasks = []
    for t in range(5):
        cls = (2 * t, 2 * t + 1)
        m = (y == cls[0]) | (y == cls[1])
        mv = (vy == cls[0]) | (vy == cls[1])
        tasks.append(Task(f"{cls[0]}/{cls[1]}", _shape(tx[m], "flat"), y[m], _shape(vx[mv], "flat"), vy[mv], cls,
                          train_clean_y=ty[m]))
    return Benchmark(f"split-{dataset}-asym{int(round(rate * 100))}", tasks, "class-il", "flat")


def recurring_benchmark(dataset="mnist", n_tasks=20, label_noise=0.0, validation=False, seed=0, root=None):
    """A longer stream: ``n_tasks`` tasks of two classes each, drawn with repeats from a fixed
    schedule, so classes come back after other classes. Each appearance brings a fresh share of
    that class's training images. Every task is scored on the full 10-class test set, so the
    final number is plain 10-class test accuracy. ``label_noise`` flips labels within the pair."""
    tx, ty, vx, vy = _images(dataset, validation, seed, root)
    sched = np.random.default_rng(0)  # the same schedule for every seed
    pairs = [tuple(sorted(sched.choice(10, 2, replace=False).tolist())) for _ in range(n_tasks)]
    counts = {c: sum(c in p for p in pairs) for c in range(10)}
    g = torch.Generator().manual_seed(50_000 + seed)
    pools = {c: torch.nonzero(ty == c).flatten()[torch.randperm(int((ty == c).sum()), generator=g)] for c in range(10)}
    used = {c: 0 for c in range(10)}
    tasks = []
    for a, b in pairs:
        idx = []
        for c in (a, b):
            n = len(pools[c]) // counts[c]
            idx.append(pools[c][used[c]: used[c] + n])
            used[c] += n
        idx = torch.cat(idx)
        y = ty[idx].clone()
        if label_noise > 0:
            flip = torch.rand(len(y), generator=g) < label_noise
            y[flip] = a + b - y[flip]
        tasks.append(Task(f"{a}/{b}", _shape(tx[idx], "flat"), y, _shape(vx, "flat"), vy, (a, b),
                          train_clean_y=ty[idx].clone() if label_noise > 0 else None))
    tag = f"recurring-{dataset}" + (f"-noise{int(round(label_noise * 100))}" if label_noise else "")
    return Benchmark(tag, tasks, "class-il", "flat")


# ----------------------------------------------------------------------------- CIFAR-10N
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
CIFAR10N_SETS = {"clean": "clean_label", "aggre": "aggre_label", "random1": "random_label1", "worse": "worse_label"}


def _read_cifar_bin(paths):
    raw = np.concatenate([np.fromfile(p, dtype=np.uint8).reshape(-1, 3073) for p in paths])
    return raw[:, 1:].reshape(-1, 3, 32, 32), raw[:, 0].astype(np.int64)


def load_cifar10(root: Path | None = None):
    """CIFAR-10 from the official binary release (no pickle), normalised per channel."""
    d = Path(root or DATA_DIR) / "cifar10" / "cifar-10-batches-bin"
    tx, ty = _read_cifar_bin([d / f"data_batch_{i}.bin" for i in range(1, 6)])
    vx, vy = _read_cifar_bin([d / "test_batch.bin"])
    mean = np.array(CIFAR_MEAN, np.float32)[None, :, None, None]
    std = np.array(CIFAR_STD, np.float32)[None, :, None, None]
    norm = lambda x: torch.from_numpy((x.astype(np.float32) / 255.0 - mean) / std)  # noqa: E731
    return norm(tx), torch.from_numpy(ty), norm(vx), torch.from_numpy(vy)


def load_cifar10n_labels(root: Path | None = None) -> dict:
    """Human annotations for the CIFAR-10 training set (Wei et al., 2022), from CIFAR-10_human.pt.

    Loaded with ``weights_only=True`` and only the numpy types the file needs allowed, so the
    file cannot run code.
    """
    from numpy._core.multiarray import _reconstruct
    allowed = [(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype,
               *[type(np.dtype(t)) for t in ("int64", "int32", "uint8")]]
    with torch.serialization.safe_globals(allowed):
        d = torch.load(Path(root or DATA_DIR) / "cifar10n" / "CIFAR-10_human.pt", weights_only=True)
    return {k: np.asarray(v).astype(np.int64) for k, v in d.items()}


_CIFAR_CACHE = {}


def cifar10n_benchmark(label_set="aggre", validation=False, seed=0, root=None):
    """Split CIFAR-10 (five two-class tasks, class-incremental) trained on CIFAR-10N human labels.

    Each task holds the images whose *annotated* label is in its class pair, the way a labelled
    dataset arrives; a mislabelled image can belong to another class altogether. Test labels are
    CIFAR-10's own. ``label_set``: clean, aggre (9% wrong), random1 (17%) or worse (40%).
    """
    key = str(root)
    if key not in _CIFAR_CACHE:
        tx, ty, vx, vy = load_cifar10(root)
        labels = load_cifar10n_labels(root)
        if not np.array_equal(labels["clean_label"], ty.numpy()):
            raise ValueError("CIFAR-10N labels are not aligned with the CIFAR-10 training set")
        _CIFAR_CACHE[key] = (tx, ty, vx, vy, labels)
    tx, ty, vx, vy, labels = _CIFAR_CACHE[key]
    y = torch.from_numpy(labels[CIFAR10N_SETS[label_set]])
    if validation:
        g = torch.Generator().manual_seed(10_000 + seed)
        idx = torch.randperm(len(y), generator=g)
        n_val = len(y) // 10
        vx, vy = tx[idx[:n_val]], ty[idx[:n_val]]  # clean labels for scoring
        tx, y, ty = tx[idx[n_val:]], y[idx[n_val:]], ty[idx[n_val:]]
    tasks = []
    for t in range(5):
        cls = (2 * t, 2 * t + 1)
        m = (y == cls[0]) | (y == cls[1])
        mv = (vy == cls[0]) | (vy == cls[1])
        tasks.append(Task(f"{cls[0]}/{cls[1]}", tx[m], y[m], vx[mv], vy[mv], cls, train_clean_y=ty[m]))
    return Benchmark(f"split-cifar10n-{label_set}", tasks, "class-il", "image")


def load_cifar100(root: Path | None = None):
    """CIFAR-100 from the official binary release (coarse label, fine label, 3072 pixels per record)."""
    d = Path(root or DATA_DIR) / "cifar100" / "cifar-100-binary"

    def read(p):
        raw = np.fromfile(p, dtype=np.uint8).reshape(-1, 3074)
        return raw[:, 2:].reshape(-1, 3, 32, 32), raw[:, 1].astype(np.int64)

    tx, ty = read(d / "train.bin")
    vx, vy = read(d / "test.bin")
    mean = np.array((0.5071, 0.4865, 0.4409), np.float32)[None, :, None, None]
    std = np.array((0.2673, 0.2564, 0.2762), np.float32)[None, :, None, None]
    norm = lambda x: torch.from_numpy((x.astype(np.float32) / 255.0 - mean) / std)  # noqa: E731
    return norm(tx), torch.from_numpy(ty), norm(vx), torch.from_numpy(vy)


def load_cifar100n_labels(root: Path | None = None) -> dict:
    """Human annotations for the CIFAR-100 training set (CIFAR-100N, Wei et al., 2022), loaded safely."""
    from numpy._core.multiarray import _reconstruct
    allowed = [(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype,
               *[type(np.dtype(t)) for t in ("int64", "int32", "uint8")]]
    with torch.serialization.safe_globals(allowed):
        d = torch.load(Path(root or DATA_DIR) / "cifar100n" / "CIFAR-100_human.pt", weights_only=True)
    return {k: np.asarray(v).astype(np.int64) for k, v in d.items()}


def cifar100n_benchmark(label_set="noisy", validation=False, seed=0, root=None):
    """Split CIFAR-100: ten tasks of ten fine classes, trained on CIFAR-100N human labels
    (``noisy``, about 40% wrong) or the original labels (``clean``). Tasks by given label."""
    key = "c100" + str(root)
    if key not in _CIFAR_CACHE:
        tx, ty, vx, vy = load_cifar100(root)
        labels = load_cifar100n_labels(root)
        if not np.array_equal(labels["clean_label"], ty.numpy()):
            raise ValueError("CIFAR-100N labels are not aligned with the CIFAR-100 training set")
        _CIFAR_CACHE[key] = (tx, ty, vx, vy, labels)
    tx, ty, vx, vy, labels = _CIFAR_CACHE[key]
    y = torch.from_numpy(labels["clean_label" if label_set == "clean" else "noisy_label"])
    tasks = []
    for t in range(10):
        cls = tuple(range(10 * t, 10 * t + 10))
        m = (y >= cls[0]) & (y <= cls[-1])
        mv = (vy >= cls[0]) & (vy <= cls[-1])
        tasks.append(Task(f"{cls[0]}-{cls[-1]}", tx[m], y[m], vx[mv], vy[mv], cls, train_clean_y=ty[m]))
    return Benchmark(f"split-cifar100n-{label_set}", tasks, "class-il", "image", n_classes=100)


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
    if base.startswith("split-mnist-asym") or base.startswith("split-fashion-asym"):
        ds, rate = base.split("-")[1], int(base.split("asym")[1]) / 100
        return asymmetric_benchmark(ds, rate, validation=validation, seed=seed, root=root)
    if base.startswith("recurring-"):
        parts = base.split("-")
        noise = int(parts[2].removeprefix("noise")) / 100 if len(parts) > 2 else 0.0
        return recurring_benchmark(dataset or parts[1], label_noise=noise, validation=validation, seed=seed, root=root)
    if base.startswith("split-cifar100n-"):
        return cifar100n_benchmark(base.removeprefix("split-cifar100n-"), validation=validation, seed=seed, root=root)
    if base.startswith("split-cifar10n-"):
        return cifar10n_benchmark(base.removeprefix("split-cifar10n-"), validation=validation, seed=seed, root=root)
    if base == "permuted-mnist":
        if dataset:
            return permuted_benchmark(dataset, n_tasks=4, n_train=2000, validation=validation, seed=seed, root=root)
        return permuted_benchmark("mnist", validation=validation, seed=seed, root=root)
    raise ValueError(f"unknown benchmark {name}")
