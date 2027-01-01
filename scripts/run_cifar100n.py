"""Second real human-noise dataset: split CIFAR-100 (10 tasks of 10 classes) trained on the
CIFAR-100N annotations (about 40% wrong) or the original labels. Small CNN, buffer 2,000
images, one pass, 5 seeds; Seahorse settings as tuned on MNIST validation data.
Writes results/raw/cifar100n.json.gz and results/tables/cifar100n.*.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import RESULTS, run_resumable, save_json_gz

SETS = ["noisy", "clean"]
METHODS = ["hippo++", "der++", "hippo", "er", "finetune", "joint"]
SEEDS = range(5)


def pfmt(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def main():
    from seahorse.evaluation import average_accuracy, mean_ci, paired_test
    from seahorse.methods import LABELS
    tuning = json.loads((RESULTS / "tuning.json").read_text())
    jobs = [(f"split-cifar100n-{ls}", m, s, dict(buffer=2000, hippo_params=tuning["hippo"]), False)
            for ls in SETS for s in SEEDS for m in METHODS]
    runs = run_resumable(jobs, RESULTS / "raw" / "cifar100n_runs", "cifar100n", keep_curve=False)
    save_json_gz([{k: r[k] for k in ("benchmark", "method", "seed", "acc", "seconds")} |
                  {"extra": {k: r["extra"].get(k) for k in ("final_noisy_share", "stream_noise_rate", "evictions")}}
                  for r in runs], RESULTS / "raw" / "cifar100n.json.gz")
    acc = {(r["benchmark"], r["method"], r["seed"]): average_accuracy(np.array(r["acc"], float)) for r in runs}
    rows = []
    lines = ["| Labels | " + " | ".join(LABELS[m].replace(" (ours)", "") for m in METHODS) + " |", "|---|" + "---:|" * len(METHODS)]
    for ls in SETS:
        b = f"split-cifar100n-{ls}"
        cells = []
        for m in METHODS:
            mm, lo, hi = mean_ci([acc[(b, m, s)] for s in SEEDS])
            rows.append(dict(label_set=ls, method=m, acc_mean=mm, acc_lo=lo, acc_hi=hi))
            cells.append(f"{100 * mm:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]")
        lines.append(f"| {'CIFAR-100N human labels' if ls == 'noisy' else 'Original labels'} | " + " | ".join(cells) + " |")
    diffs = ["", "| Labels | Seahorse + DER++ minus DER++ | Seahorse minus ER |", "|---|---:|---:|"]
    for ls in SETS:
        b = f"split-cifar100n-{ls}"
        d1, p1 = paired_test([acc[(b, "hippo++", s)] for s in SEEDS], [acc[(b, "der++", s)] for s in SEEDS])
        d2, p2 = paired_test([acc[(b, "hippo", s)] for s in SEEDS], [acc[(b, "er", s)] for s in SEEDS])
        wins = sum(acc[(b, "hippo++", s)] > acc[(b, "der++", s)] for s in SEEDS)
        diffs.append(f"| {ls} | {100 * d1:+.1f} (p{pfmt(p1)}, better on {wins}/5 seeds) | {100 * d2:+.1f} (p{pfmt(p2)}) |")
    out = RESULTS / "tables"
    pd.DataFrame(rows).to_csv(out / "cifar100n.csv", index=False, float_format="%.5f")
    (out / "cifar100n.md").write_text("\n".join(lines + diffs) + "\n")
    print((out / "cifar100n.md").read_text())


if __name__ == "__main__":
    main()
