"""Main experiments. Reads the validation-tuned settings from results/tuning.json.

1. Every method on five benchmarks, 5 seeds each (buffer 500 traces, replay batch 32).
2. Buffer-size sweep (200 / 500 / 1000 / 2000) for the replay methods on split MNIST and split Fashion-MNIST.
3. Label-noise sweep (0 / 10 / 30 / 50%) on split MNIST.

Raw per-run results go to results/raw/*.json.gz; summaries are written by summarize.py.
"""
from __future__ import annotations

import argparse
import json

from _common import RESULTS, run_jobs, save_json_gz

SEEDS = [0, 1, 2, 3, 4]
BENCHMARKS = ["split-mnist", "split-fashion", "split-mnist-noise30", "permuted-mnist", "split-mnist-rows"]
MAIN_METHODS = ["finetune", "joint", "ewc", "er", "er-balanced", "der++", "hippo", "hippo++",
                "hippo-no-schedule", "hippo-no-forgetting-rule", "hippo-no-reinforcement",
                "hippo-forget-weak", "hippo-forget-consolidated"]
REPLAY = ["er", "er-balanced", "der++", "hippo", "hippo++"]


def kwargs_for(bench, method, tuning, buffer=500):
    kw = dict(buffer=buffer, hippo_params=tuning["hippo"])
    if method == "ewc":
        kw["ewc_lambda"] = tuning["ewc"]["permuted-mnist" if bench.startswith("permuted") else "split-mnist"]["best"]
    return kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="synthetic data, 1 seed, a few methods (dry run)")
    ap.add_argument("--only", choices=["main", "buffer", "noise"], default=None)
    a = ap.parse_args()
    tuning = json.loads((RESULTS / ("tuning_quick.json" if a.quick else "tuning.json")).read_text())
    seeds = SEEDS[:1] if a.quick else SEEDS
    sfx = ":synthetic" if a.quick else ""
    methods = ["finetune", "ewc", "er", "hippo"] if a.quick else MAIN_METHODS
    benches = ["split-mnist", "permuted-mnist"] if a.quick else BENCHMARKS
    raw = RESULTS / ("raw_quick" if a.quick else "raw")

    if a.only in (None, "main"):
        for b in benches:
            jobs = [(b + sfx, m, s, kwargs_for(b, m, tuning), False) for m in methods for s in seeds]
            save_json_gz(run_jobs(jobs, b), raw / f"main_{b}.json.gz")
    if a.quick:
        return
    if a.only in (None, "buffer"):
        jobs = [(b, m, s, kwargs_for(b, m, tuning, buffer=n), False)
                for b in ["split-mnist", "split-fashion"] for n in [200, 1000, 2000] for m in REPLAY for s in seeds]
        save_json_gz(run_jobs(jobs, "buffer"), raw / "buffer_sweep.json.gz")
    if a.only in (None, "noise"):
        jobs = [(f"split-mnist-noise{p}", m, s, kwargs_for("split", m, tuning), False)
                for p in [10, 50] for m in REPLAY for s in seeds]
        save_json_gz(run_jobs(jobs, "noise"), raw / "noise_sweep.json.gz")


if __name__ == "__main__":
    main()
