"""Noise-robust continual-learning baselines (purification step of SPR and of CNLL, both on
DER++), against Seahorse + DER++ and DER++ at the same memory size and replay budget.
Streams: split MNIST with 30% noise, Fashion-MNIST with similar classes confused (30%),
CIFAR-10N one-annotator and worst label sets. 5 seeds.
Writes results/raw/purification.json.gz and results/tables/purification.*.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import RESULTS, run_resumable, save_json_gz

STREAMS = [("split-mnist-noise30", 500), ("split-fashion-asym30", 500),
           ("split-cifar10n-random1", 1000), ("split-cifar10n-worse", 1000)]
METHODS = ["spr-lite++", "cnll-lite++"]
SEEDS = range(5)
NAMES = {"split-mnist-noise30": "MNIST, 30% flips", "split-fashion-asym30": "Fashion, similar classes (30%)",
         "split-cifar10n-random1": "CIFAR-10N, one annotator", "split-cifar10n-worse": "CIFAR-10N, worst labels"}


def pfmt(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def main():
    from seahorse.evaluation import average_accuracy, mean_ci, paired_test
    tuning = json.loads((RESULTS / "tuning.json").read_text())
    jobs = [(b, m, s, dict(buffer=n, hippo_params=tuning["hippo"]), False) for b, n in STREAMS for m in METHODS for s in SEEDS]
    runs = run_resumable(jobs, RESULTS / "raw" / "purification_runs", "purification", keep_curve=False)
    acc = {(r["benchmark"], r["method"], r["seed"]): average_accuracy(np.array(r["acc"], float)) for r in runs}
    mis = {(r["benchmark"], r["method"], r["seed"]): r["extra"]["final_noisy_share"] for r in runs}
    # reference runs: DER++ and Seahorse + DER++ from the earlier studies (same seeds and settings)
    from _common import load_json_gz
    refs = []
    refs += load_json_gz(RESULTS / "raw" / "main_split-mnist-noise30.json.gz")
    refs += load_json_gz(RESULTS / "raw" / "harder_streams.json.gz")
    refs += load_json_gz(RESULTS / "raw" / "cifar10n.json.gz")
    refs += load_json_gz(RESULTS / "raw" / "forgetting.json.gz")  # same settings; records memory contents
    for r in refs:
        if r["method"] in ("der++", "hippo++"):
            acc.setdefault((r["benchmark"], r["method"], r["seed"]), average_accuracy(np.array(r["acc"], float)))
            if r.get("extra") and r["extra"].get("final_noisy_share") is not None:
                mis.setdefault((r["benchmark"], r["method"], r["seed"]), r["extra"]["final_noisy_share"])
    cols = ["der++", "spr-lite++", "cnll-lite++", "hippo++"]
    head = ["DER++", "SPR-style purification", "CNLL-style purification", "Seahorse + DER++"]
    lines = ["| Stream | " + " | ".join(head) + " | Seahorse minus best purifier |", "|---|" + "---:|" * 5]
    rows = []
    for b, _ in STREAMS:
        cells = []
        for m in cols:
            v = [acc[(b, m, s)] for s in SEEDS if (b, m, s) in acc]
            mm, lo, hi = mean_ci(v)
            mm_mis = np.nan if not any((b, m, s) in mis for s in SEEDS) else np.nanmean([mis.get((b, m, s), np.nan) for s in SEEDS])
            rows.append(dict(benchmark=b, method=m, acc_mean=mm, acc_lo=lo, acc_hi=hi, memory_mislabelled=mm_mis))
            cells.append(f"{100 * mm:.1f}" + ("" if np.isnan(mm_mis) else f" ({100 * mm_mis:.0f}%)"))
        best = max(["spr-lite++", "cnll-lite++"], key=lambda m: np.mean([acc[(b, m, s)] for s in SEEDS]))
        d, p = paired_test([acc[(b, "hippo++", s)] for s in SEEDS], [acc[(b, best, s)] for s in SEEDS])
        lines.append(f"| {NAMES[b]} | " + " | ".join(cells) + f" | {100 * d:+.1f} (p{pfmt(p)}) |")
    out = RESULTS / "tables"
    pd.DataFrame(rows).to_csv(out / "purification.csv", index=False, float_format="%.5f")
    (out / "purification.md").write_text("Final accuracy (%), mean of 5 seeds. In brackets, the share of mislabelled images in the final memory (for DER++ and Seahorse + DER++ on CIFAR-10N, from seeds 0 to 2 of the forgetting analysis).\n\n" + "\n".join(lines) + "\n")
    print((out / "purification.md").read_text())


if __name__ == "__main__":
    main()
