"""Shared helpers for the scripts: paths, the parallel runner and result storage."""
from __future__ import annotations

import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
WORKERS = int(os.environ.get("SEAHORSE_WORKERS", os.cpu_count() or 1))


def _job(args):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from seahorse.data import make_benchmark
    from seahorse.train import run
    bench_name, method, seed, kw, validation = args
    bench = make_benchmark(bench_name, validation=validation, seed=seed)
    out = run(bench, method, seed, **{k: v for k, v in kw.items() if k != "tag"})
    out["acc"] = np.asarray(out["acc"]).tolist()
    out["curve"] = np.asarray(out["curve"]).tolist()
    return dict(benchmark=bench_name, method=method, seed=seed, validation=validation,
                kw={k: v for k, v in kw.items()}, **out)


def run_jobs(jobs, desc=""):
    """Run (benchmark, method, seed, kwargs, validation) jobs in parallel, one thread each."""
    results = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for i, r in enumerate(ex.map(_job, jobs), 1):
            results.append(r)
            print(f"[{desc} {i}/{len(jobs)}] {r['benchmark']:<22} {r['method']:<26} seed {r['seed']}  "
                  f"{r['seconds']:.0f}s", flush=True)
    return results


def save_json_gz(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(obj, f)


def load_json_gz(path: Path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def run_resumable(jobs, folder: Path, desc="", keep_curve=True):
    """Run jobs in parallel, saving each result as soon as it finishes; skip jobs already saved.

    Returns all results in the order of ``jobs``.
    """
    from concurrent.futures import as_completed
    folder.mkdir(parents=True, exist_ok=True)

    def name(j):
        extra = "".join(f"_{k}{v}" for k, v in sorted(j[3].items()) if k not in ("hippo_params",))
        return f"{j[0]}_{j[1]}_s{j[2]}{extra}.json.gz".replace(":", "-")

    # The committed results keep every run of a study in one file next to the (uncommitted)
    # per-run folder, so tables and figures can be rebuilt from a fresh clone without training.
    bundle_path = folder.parent / f"{folder.name}.json.gz"
    bundle = load_json_gz(bundle_path) if bundle_path.exists() else {}
    for j in jobs:
        if not (folder / name(j)).exists() and name(j) in bundle:
            save_json_gz(bundle[name(j)], folder / name(j))
    todo = [j for j in jobs if not (folder / name(j)).exists()]
    print(f"[{desc}] {len(jobs) - len(todo)} of {len(jobs)} runs already done", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(_job, j): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if not keep_curve:
                r["curve"] = []
            save_json_gz(r, folder / name(futs[f]))
            print(f"[{desc} {i}/{len(todo)}] {r['benchmark']:<24} {r['method']:<28} seed {r['seed']}  {r['seconds']:.0f}s", flush=True)
    runs = [load_json_gz(folder / name(j)) for j in jobs]
    save_json_gz({name(j): r for j, r in zip(jobs, runs)}, bundle_path)
    return runs
