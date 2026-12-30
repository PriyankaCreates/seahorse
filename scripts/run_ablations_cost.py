"""Ablations of Seahorse + DER++ on real human label noise, and the cost table.

Ablations: each Seahorse mechanism removed in turn, on CIFAR-10N's one-annotator (17% wrong)
and worst (40% wrong) label sets, 5 seeds, paired with the full model's seeds 0-4.
Cost: wall-clock time per run and extra memory per stored image, Seahorse vs DER++, from
the runs already saved (all runs used one CPU thread under the same load).
Writes results/tables/cifar10n_ablations.* and results/tables/cost.*.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import RESULTS, load_json_gz, run_resumable

VARIANTS = ["hippo++-no-schedule", "hippo++-no-reinforcement", "hippo++-no-forgetting-rule",
            "hippo++-forget-weak", "hippo++-forget-consolidated"]
SETS = ["random1", "worse"]
SEEDS = range(5)


def pfmt(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def main():
    from seahorse.evaluation import average_accuracy, mean_ci, paired_test
    from seahorse.methods import LABELS
    tuning = json.loads((RESULTS / "tuning.json").read_text())
    jobs = [(f"split-cifar10n-{ls}", m, s, dict(buffer=1000, hippo_params=tuning["hippo"]), False)
            for ls in SETS for s in SEEDS for m in VARIANTS]
    runs = run_resumable(jobs, RESULTS / "raw" / "cifar10n_ablation_runs", "ablations", keep_curve=False)
    base = {}
    for p in (RESULTS / "raw" / "cifar10n_runs").glob("*.json.gz"):
        r = load_json_gz(p)
        if r["method"] in ("hippo++", "der++"):
            base[(r["benchmark"], r["method"], r["seed"])] = average_accuracy(np.array(r["acc"], float))
    acc = {(r["benchmark"], r["method"], r["seed"]): average_accuracy(np.array(r["acc"], float)) for r in runs}
    acc.update(base)
    rows, lines = [], ["| Variant | One annotator (17% wrong) | Worst labels (40% wrong) |", "|---|---:|---:|"]
    for m in ["hippo++", *VARIANTS, "der++"]:
        cells = []
        for ls in SETS:
            b = f"split-cifar10n-{ls}"
            v = [acc[(b, m, s)] for s in SEEDS]
            full = [acc[(b, "hippo++", s)] for s in SEEDS]
            mm, lo, hi = mean_ci(v)
            d, p = paired_test(v, full) if m != "hippo++" else (0.0, float("nan"))
            rows.append(dict(method=m, label_set=ls, acc_mean=mm, acc_lo=lo, acc_hi=hi, diff_vs_full=d, p_vs_full=p))
            cells.append(f"{100 * mm:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]" + ("" if m == "hippo++" else f", {100 * d:+.1f} (p{pfmt(p)})"))
        name = "Full model (Seahorse + DER++)" if m == "hippo++" else ("DER++ (no Seahorse memory)" if m == "der++" else LABELS[m].replace(" (on DER++)", ""))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    out = RESULTS / "tables"
    pd.DataFrame(rows).to_csv(out / "cifar10n_ablations.csv", index=False, float_format="%.5f")
    (out / "cifar10n_ablations.md").write_text("Seeds 0-4; differences are paired against the full model.\n\n" + "\n".join(lines) + "\n")
    print((out / "cifar10n_ablations.md").read_text())

    # ---- cost
    secs = {}
    for p in list((RESULTS / "raw" / "cifar10n_runs").glob("*.json.gz")):
        r = load_json_gz(p)
        secs.setdefault(("CIFAR-10N (CNN)", r["method"]), []).append(r["seconds"])
    for b in ["split-mnist", "split-mnist-noise30"]:
        for r in load_json_gz(RESULTS / "raw" / f"main_{b}.json.gz"):
            secs.setdefault(("Split MNIST (MLP)", r["method"]), []).append(r["seconds"])
    crow, clines = [], ["| Benchmark | DER++ time per run | Seahorse + DER++ time per run | Extra time | ER | Seahorse |",
                        "|---|---:|---:|---:|---:|---:|"]
    for bench in ["Split MNIST (MLP)", "CIFAR-10N (CNN)"]:
        t = {m: float(np.mean(secs[(bench, m)])) for m in ("der++", "hippo++", "er", "hippo") if (bench, m) in secs}
        crow.append(dict(benchmark=bench, **{f"seconds_{k}": v for k, v in t.items()}))
        clines.append(f"| {bench} | {t['der++']:.1f} s | {t['hippo++']:.1f} s | {100 * (t['hippo++'] / t['der++'] - 1):+.0f}% | "
                      f"{t['er']:.1f} s | {t['hippo']:.1f} s |")
    extra_bytes = 8 + 8 + 8  # stability (float64), last review step (float64), review count (int64) per stored image
    img_mnist, img_cifar = 784 * 4, 3072 * 4
    note = (f"\nExtra memory: {extra_bytes} bytes per stored image (stability, last review, review count), "
            f"{100 * extra_bytes / img_mnist:.1f}% of an MNIST image and {100 * extra_bytes / img_cifar:.2f}% of a CIFAR image "
            f"as stored (float32). No extra forward or backward passes: the recall test reuses the replay forward pass.\n")
    pd.DataFrame(crow).to_csv(out / "cost.csv", index=False, float_format="%.2f")
    (out / "cost.md").write_text("Mean wall-clock seconds per run, one CPU thread, same load for every method.\n\n" + "\n".join(clines) + "\n" + note)
    print((out / "cost.md").read_text())


if __name__ == "__main__":
    main()
