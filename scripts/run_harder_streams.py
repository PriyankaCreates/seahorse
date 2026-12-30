"""Harder streams: class-dependent label noise and longer streams where classes come back.

* Class-dependent noise: Fashion-MNIST (T-shirt/shirt, pullover/coat, sneaker/ankle boot
  confused at 30% or 45%) and MNIST (2->7, 7->1, 3->8, 5<->6 at 30%); tasks by given label.
* Recurring streams: 20 two-class tasks drawn with repeats, clean or with 30% within-pair noise,
  scored on the full 10-class test set.
All MLP, buffer 500, 5 seeds, Seahorse settings as tuned on MNIST validation data.
Writes results/raw/harder_streams.json.gz and results/tables/harder_streams.*.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import RESULTS, run_resumable, save_json_gz

BENCHES = ["split-fashion-asym30", "split-fashion-asym45", "split-mnist-asym30",
           "recurring-mnist", "recurring-mnist-noise30", "recurring-fashion", "recurring-fashion-noise30"]
METHODS = ["finetune", "er", "er-balanced", "der++", "hippo", "hippo++"]
SEEDS = range(5)
NAMES = {"split-fashion-asym30": "Fashion, similar classes confused (30%)",
         "split-fashion-asym45": "Fashion, similar classes confused (45%)",
         "split-mnist-asym30": "MNIST, similar digits confused (30%)",
         "recurring-mnist": "MNIST, 20 tasks, classes recur (clean)",
         "recurring-mnist-noise30": "MNIST, 20 tasks, classes recur (30% noise)",
         "recurring-fashion": "Fashion, 20 tasks, classes recur (clean)",
         "recurring-fashion-noise30": "Fashion, 20 tasks, classes recur (30% noise)"}


def pfmt(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def main():
    from seahorse.evaluation import average_accuracy, mean_ci, paired_test
    from seahorse.methods import LABELS
    tuning = json.loads((RESULTS / "tuning.json").read_text())
    jobs = [(b, m, s, dict(buffer=500, hippo_params=tuning["hippo"]), False) for b in BENCHES for m in METHODS for s in SEEDS]
    runs = run_resumable(jobs, RESULTS / "raw" / "harder_stream_runs", "harder", keep_curve=False)
    slim = [{k: r[k] for k in ("benchmark", "method", "seed", "acc", "seconds")} |
            {"extra": {k: r["extra"].get(k) for k in ("final_noisy_share", "stream_noise_rate", "evictions")}} for r in runs]
    save_json_gz(slim, RESULTS / "raw" / "harder_streams.json.gz")
    acc = {(r["benchmark"], r["method"], r["seed"]): average_accuracy(np.array(r["acc"], float)) for r in runs}
    noisy = {(r["benchmark"], r["method"], r["seed"]): r["extra"].get("final_noisy_share") for r in runs}
    rows = []
    lines = ["| Stream | " + " | ".join(LABELS[m].replace(" (ours)", "") for m in METHODS) + " | Seahorse+DER++ minus DER++ |",
             "|---|" + "---:|" * (len(METHODS) + 1)]
    for b in BENCHES:
        cells = []
        for m in METHODS:
            v = [acc[(b, m, s)] for s in SEEDS]
            mm, lo, hi = mean_ci(v)
            rows.append(dict(benchmark=b, method=m, acc_mean=mm, acc_lo=lo, acc_hi=hi,
                             memory_mislabelled=float(np.mean([noisy[(b, m, s)] or 0 for s in SEEDS]))))
            cells.append(f"{100 * mm:.1f}")
        d, p = paired_test([acc[(b, "hippo++", s)] for s in SEEDS], [acc[(b, "der++", s)] for s in SEEDS])
        lines.append(f"| {NAMES[b]} | " + " | ".join(cells) + f" | {100 * d:+.1f} (p{pfmt(p)}) |")
    out = RESULTS / "tables"
    pd.DataFrame(rows).to_csv(out / "harder_streams.csv", index=False, float_format="%.5f")
    (out / "harder_streams.md").write_text("Final accuracy (%), mean of 5 seeds; recurring streams scored on the full 10-class test set.\n\n" + "\n".join(lines) + "\n")
    print((out / "harder_streams.md").read_text())


if __name__ == "__main__":
    main()
