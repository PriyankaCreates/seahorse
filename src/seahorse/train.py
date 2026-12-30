"""Run one method on one benchmark for one seed and return everything needed to score it."""
from __future__ import annotations

import time

import numpy as np
import torch

from .data import Benchmark
from .methods import build_learner
from .models import make_model

# Per-benchmark optimiser settings (fixed before any results were looked at).
OPTIM = {"flat": dict(lr=0.05, optimizer="sgd"), "rows": dict(lr=1e-3, optimizer="adam"),
         "image": dict(lr=0.03, optimizer="sgd"), "image-resnet": dict(lr=0.03, optimizer="sgd")}


@torch.no_grad()
def accuracy(model, x, y, batch=2000):
    model.eval()
    correct = 0
    for i in range(0, len(y), batch):
        correct += (model(x[i:i + batch]).argmax(1) == y[i:i + batch]).sum().item()
    return correct / max(1, len(y))


def run(bench: Benchmark, method: str, seed: int, *, buffer=500, batch=32, replay_batch=32, epochs=1,
        probe_every=50, probe_size=500, ewc_lambda=100.0, hippo_params=None, backbone=None):
    """Train on the task stream; return the accuracy matrix and a fine-grained forgetting curve.

    ``acc[i, j]`` is test accuracy on task j after training on task i. The forgetting curve
    tracks accuracy on (a fixed subset of) task 0's test set every ``probe_every`` steps.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    model = make_model(backbone or bench.input_kind, bench.n_classes)
    x_shape = tuple(bench.tasks[0].train_x.shape[1:])
    opt = OPTIM[backbone or bench.input_kind]
    g = torch.Generator().manual_seed(seed)
    T = len(bench.tasks)
    acc = np.full((T, T), np.nan)
    probe_x, probe_y = bench.tasks[0].test_x[:probe_size], bench.tasks[0].test_y[:probe_size]
    curve = []

    if method == "joint":  # i.i.d. training on the union of all tasks, same number of updates
        learner = build_learner("finetune", model, x_shape, **opt)
        x = torch.cat([t.train_x for t in bench.tasks])
        y = torch.cat([t.train_y for t in bench.tasks])
        for _ in range(epochs):
            perm = torch.randperm(len(y), generator=g)
            for i in range(0, len(y), batch):
                b = perm[i:i + batch]
                learner.observe(x[b], y[b], 0, 0)
        acc[T - 1] = [accuracy(model, t.test_x, t.test_y) for t in bench.tasks]
        return dict(acc=acc, curve=np.zeros((0, 2)), seconds=time.time() - t0, extra={})

    learner = build_learner(method, model, x_shape, buffer=buffer, replay_batch=replay_batch, seed=seed,
                            ewc_lambda=ewc_lambda, hippo_params=hippo_params, n_classes=bench.n_classes, **opt)
    step = 0
    composition = []
    for ti, task in enumerate(bench.tasks):
        groups_all = task.train_y.numpy() if bench.scenario == "class-il" else np.full(len(task.train_y), ti)
        for _ in range(epochs):
            perm = torch.randperm(len(task.train_y), generator=g)
            for i in range(0, len(perm), batch):
                b = perm[i:i + batch]
                noisy = None if task.train_clean_y is None else (task.train_y[b] != task.train_clean_y[b]).numpy()
                learner.observe(task.train_x[b], task.train_y[b], ti, step, groups=groups_all[b.numpy()], noisy=noisy)
                step += 1
                if step % probe_every == 0:
                    curve.append((step, accuracy(model, probe_x, probe_y)))
        learner.end_task(ti, task.train_x, task.train_y)
        acc[ti, : ti + 1] = [accuracy(model, t.test_x, t.test_y) for t in bench.tasks[: ti + 1]]
        acc[ti, ti + 1:] = [accuracy(model, t.test_x, t.test_y) for t in bench.tasks[ti + 1:]]
        if learner.uses_memory:
            composition.append(learner.mem.composition().tolist())

    extra = {}
    if learner.uses_memory:
        mem = learner.mem
        stream_noise = [float((t.train_y != t.train_clean_y).float().mean()) for t in bench.tasks
                        if t.train_clean_y is not None]
        extra = dict(composition=composition, evicted=mem.n_evicted,
                     evictions=[[r, n, c] for (r, n), c in mem.evictions.items()],
                     final_noisy_share=float(mem.noisy[: mem.size].mean()) if mem.size else 0.0,
                     stream_noise_rate=float(np.mean(stream_noise)) if stream_noise else 0.0,
                     final_stability=mem.stability[: mem.size].tolist(),
                     final_task=mem.task[: mem.size].tolist(),
                     reviews=mem.reviews[: mem.size].tolist(),
                     replay_by_task=np.array(learner.replay_log).tolist() if method in {"er", "er-balanced", "hippo"} else None)
    return dict(acc=acc, curve=np.array(curve), seconds=time.time() - t0, extra=extra)
