"""Pick hyperparameters on validation data only (10% of the training set held out, separate seeds).

* Hippocampal replay: forgetting rule, stability growth on recall, and the uniform floor of the
  replay schedule. Scored by the mean validation accuracy over clean and 30%-label-noise
  split MNIST, so one setting has to work whether or not the stream is clean.
* Online EWC: lambda, per benchmark family (split vs permuted).

Writes results/tuning.json, which run_benchmarks.py reads.
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from _common import RESULTS, run_jobs

TUNE_SEEDS = [100, 101, 102]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="synthetic data, one seed (dry run)")
    a = ap.parse_args()
    from seahorse.evaluation import average_accuracy
    seeds = TUNE_SEEDS[:1] if a.quick else TUNE_SEEDS
    sfx = ":synthetic" if a.quick else ""

    forget_rules = [("weak", 0, 3), ("weak", 3, 3), ("consolidated", 0, 3), ("random", 0, 3), ("hybrid", 0, 2), ("hybrid", 0, 3)]
    grid = [dict(evict=e, min_reviews=m, fail_streak=k, grow=g, eps=eps)
            for (e, m, k), g, eps in itertools.product(forget_rules, [1.5, 2.0, 4.0], [0.1, 1.0])]
    if a.quick:
        grid = grid[:2]
    benches = ["split-mnist", "split-mnist-noise30"]
    jobs = [(b + sfx, "hippo", s, dict(hippo_params=p), True) for p in grid for b in benches for s in seeds]
    lams = [1.0, 10.0, 100.0, 1000.0] if not a.quick else [10.0]
    ewc_benches = ["split-mnist", "permuted-mnist"]
    jobs += [(b + sfx, "ewc", s, dict(ewc_lambda=l), True) for l in lams for b in ewc_benches for s in seeds]
    res = run_jobs(jobs, "tune")

    def score(method, key, val, benches_):
        return float(np.mean([average_accuracy(np.array(r["acc"])) for r in res
                              if r["method"] == method and r["kw"].get(key) == val and r["benchmark"].split(":")[0] in benches_]))

    rows = []
    for p in grid:
        per = {b: score("hippo", "hippo_params", p, [b]) for b in benches}
        rows.append(dict(**p, **per, mean=float(np.mean(list(per.values())))))
    best = max(rows, key=lambda r: r["mean"])
    ewc = {}
    for b in ewc_benches:
        sc = {l: score("ewc", "ewc_lambda", l, [b]) for l in lams}
        ewc[b] = dict(best=max(sc, key=sc.get), scores=sc)
    out = dict(hippo={k: best[k] for k in ("evict", "min_reviews", "fail_streak", "grow", "eps")}, hippo_grid=rows, ewc=ewc,
               seeds=seeds, note="validation split of the training set; test set never used")
    (RESULTS / ("tuning_quick.json" if a.quick else "tuning.json")).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["hippo"]), {b: v["best"] for b, v in ewc.items()})


if __name__ == "__main__":
    main()
