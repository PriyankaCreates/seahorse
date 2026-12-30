import gzip

import numpy as np
import torch

from seahorse.data import make_benchmark, read_idx, split_benchmark
from seahorse.evaluation import average_accuracy, backward_transfer, forgetting, mean_ci


def test_read_idx_roundtrip(tmp_path):
    arr = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    header = bytes([0, 0, 8, 3]) + b"".join(int(d).to_bytes(4, "big") for d in arr.shape)
    p = tmp_path / "x.gz"
    with gzip.open(p, "wb") as f:
        f.write(header + arr.tobytes())
    assert np.array_equal(read_idx(p), arr)


def test_split_tasks_are_disjoint_class_pairs():
    b = make_benchmark("split-mnist:synthetic")
    assert b.scenario == "class-il" and len(b.tasks) == 5
    for t, task in enumerate(b.tasks):
        assert set(task.train_y.unique().tolist()) <= {2 * t, 2 * t + 1}
        assert set(task.test_y.unique().tolist()) <= {2 * t, 2 * t + 1}


def test_label_noise_stays_inside_the_task_and_spares_test_labels():
    clean = split_benchmark("synthetic", seed=0)
    noisy = split_benchmark("synthetic", label_noise=0.3, seed=0)
    for c, n in zip(clean.tasks, noisy.tasks):
        frac = (c.train_y != n.train_y).float().mean().item()
        assert 0.2 < frac < 0.4
        assert set(n.train_y.unique().tolist()) <= set(c.classes)
        assert torch.equal(c.test_y, n.test_y)


def test_rows_input_shape():
    b = make_benchmark("split-mnist-rows:synthetic")
    assert b.tasks[0].train_x.shape[1:] == (28, 28)


def test_permuted_tasks_share_labels_and_differ_in_pixels():
    b = make_benchmark("permuted-mnist:synthetic")
    assert b.scenario == "domain-il"
    assert not torch.equal(b.tasks[0].test_x, b.tasks[1].test_x)
    assert torch.equal(b.tasks[0].test_y, b.tasks[1].test_y)


def test_metrics():
    acc = np.array([[0.9, np.nan, np.nan], [0.6, 0.95, np.nan], [0.5, 0.7, 0.99]])
    assert np.isclose(average_accuracy(acc), (0.5 + 0.7 + 0.99) / 3)
    assert np.isclose(forgetting(acc), ((0.9 - 0.5) + (0.95 - 0.7)) / 2)
    assert np.isclose(backward_transfer(acc), ((0.5 - 0.9) + (0.7 - 0.95)) / 2)
    m, lo, hi = mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and lo < 2.0 < hi


def test_cifar10n_split_uses_annotated_labels_when_data_present():
    import pytest
    from seahorse.data import DATA_DIR
    if not (DATA_DIR / "cifar10n" / "CIFAR-10_human.pt").exists() or not (DATA_DIR / "cifar10" / "cifar-10-batches-bin").exists():
        pytest.skip("CIFAR-10 / CIFAR-10N not downloaded")
    b = make_benchmark("split-cifar10n-worse")
    assert b.tasks[0].train_x.shape[1:] == (3, 32, 32)
    for t, task in enumerate(b.tasks):
        assert set(task.train_y.unique().tolist()) <= {2 * t, 2 * t + 1}
