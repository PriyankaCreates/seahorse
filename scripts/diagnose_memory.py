"""What does the store keep? On split MNIST with 30% label noise, track the share of mislabelled
traces in the memory over training for ER (reservoir), ER (balanced) and hippocampal replay.

Each stored image is matched back to its source example by its bytes, so the clean label is
known without changing any training code. Writes results/raw/memory_diagnostic.json.gz.
"""
from __future__ import annotations

import numpy as np
import torch

from _common import RESULTS, WORKERS, save_json_gz
from concurrent.futures import ProcessPoolExecutor
import json

SEEDS = [0, 1, 2, 3, 4]


def _one(args):
    method, seed, hippo_params = args
    torch.set_num_threads(1)
    from seahorse.data import make_benchmark
    from seahorse.methods import build_learner
    from seahorse.models import make_model
    from seahorse.train import OPTIM

    noisy = make_benchmark("split-mnist-noise30", seed=seed)
    clean = make_benchmark("split-mnist", seed=seed)
    lookup = {}
    for tn, tc in zip(noisy.tasks, clean.tasks):
        for x, y in zip(tc.train_x.numpy(), tc.train_y.numpy()):
            lookup[x.tobytes()] = int(y)
    torch.manual_seed(seed)
    model = make_model("flat")
    learner = build_learner(method, model, (784,), buffer=500, seed=seed, hippo_params=hippo_params, **OPTIM["flat"])
    g = torch.Generator().manual_seed(seed)
    step, trace = 0, []
    for ti, task in enumerate(noisy.tasks):
        perm = torch.randperm(len(task.train_y), generator=g)
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            learner.observe(task.train_x[b], task.train_y[b], ti, step, groups=task.train_y[b].numpy())
            step += 1
            if step % 100 == 0:
                mem = learner.mem
                xs = mem.x[: mem.size].numpy()
                cl = np.array([lookup.get(x.tobytes(), -1) for x in xs])
                ok = cl >= 0
                trace.append((step, float((mem.y[: mem.size].numpy()[ok] != cl[ok]).mean())))
    return dict(method=method, seed=seed, trace=trace)


def main():
    tuning = json.loads((RESULTS / "tuning.json").read_text())
    jobs = [(m, s, tuning["hippo"]) for m in ["er", "er-balanced", "hippo"] for s in SEEDS]
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        out = list(ex.map(_one, jobs))
    save_json_gz(out, RESULTS / "raw" / "memory_diagnostic.json.gz")
    for m in ["er", "er-balanced", "hippo"]:
        final = [r["trace"][-1][1] for r in out if r["method"] == m]
        print(m, "final share mislabelled in store:", np.mean(final))


if __name__ == "__main__":
    main()
