"""The main CIFAR-10N comparison on the standard backbone: the reduced ResNet-18 of GEM, ER
and DER (1.1 M parameters). DER++ vs Seahorse + DER++, original / one-annotator / worst
labels, buffer 1,000, one pass, 5 seeds. Writes results/tables/cifar10n_resnet.*.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import RESULTS, run_resumable, save_json_gz

SETS = ["clean", "random1", "worse"]
METHODS = ["hippo++", "der++"]
SEEDS = range(5)


def pfmt(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def main():
    from seahorse.evaluation import average_accuracy, mean_ci, paired_test
    tuning = json.loads((RESULTS / "tuning.json").read_text())
    jobs = [(f"split-cifar10n-{ls}", m, s, dict(buffer=1000, hippo_params=tuning["hippo"], backbone="image-resnet"), False)
            for s in SEEDS for ls in SETS for m in METHODS]
    runs = run_resumable(jobs, RESULTS / "raw" / "resnet_runs", "resnet", keep_curve=False)
    save_json_gz([{k: r[k] for k in ("benchmark", "method", "seed", "acc", "seconds")} for r in runs],
                 RESULTS / "raw" / "cifar10n_resnet.json.gz")
    acc = {(r["benchmark"], r["method"], r["seed"]): average_accuracy(np.array(r["acc"], float)) for r in runs}
    lines = ["| Labels | DER++ | Seahorse + DER++ | Difference |", "|---|---:|---:|---:|"]
    rows = []
    for ls in SETS:
        b = f"split-cifar10n-{ls}"
        v = {m: [acc[(b, m, s)] for s in SEEDS] for m in METHODS}
        ci = {m: mean_ci(v[m]) for m in METHODS}
        d, p = paired_test(v["hippo++"], v["der++"])
        wins = sum(a > c for a, c in zip(v["hippo++"], v["der++"]))
        for m in METHODS:
            rows.append(dict(label_set=ls, method=m, acc_mean=ci[m][0], acc_lo=ci[m][1], acc_hi=ci[m][2]))
        lines.append(f"| {ls} | {100 * ci['der++'][0]:.1f} [{100 * ci['der++'][1]:.1f}, {100 * ci['der++'][2]:.1f}] | "
                     f"{100 * ci['hippo++'][0]:.1f} [{100 * ci['hippo++'][1]:.1f}, {100 * ci['hippo++'][2]:.1f}] | "
                     f"{100 * d:+.1f} (p{pfmt(p)}, better on {wins}/5) |")
    # What the memory holds at the end, and how much of Seahorse's forgetting went through the
    # failed-recall rule (the rest removes the most consolidated trace of the largest class).
    mem = ["", "| Labels | Mislabelled in final memory, DER++ | Mislabelled in final memory, Seahorse + DER++ | "
           "Seahorse forgetting by failed recall | Mislabelled among those |", "|---|---:|---:|---:|---:|"]
    for ls in SETS[1:]:
        b = f"split-cifar10n-{ls}"
        sel = {m: [r for r in runs if r["benchmark"] == b and r["method"] == m] for m in METHODS}
        share = {m: 100 * np.mean([r["extra"]["final_noisy_share"] for r in sel[m]]) for m in METHODS}
        ev = {}
        for r in sel["hippo++"]:
            for reason, noisy, n in r["extra"]["evictions"]:
                ev[(reason, noisy)] = ev.get((reason, noisy), 0) + n
        total = sum(ev.values())
        failing = ev.get(("failing", True), 0) + ev.get(("failing", False), 0)
        rows_mem = (f"| {ls} | {share['der++']:.1f}% | {share['hippo++']:.1f}% | {100 * failing / total:.0f}% | "
                    f"{100 * ev.get(('failing', True), 0) / max(failing, 1):.0f}% |")
        mem.append(rows_mem)
    lines += mem
    out = RESULTS / "tables"
    pd.DataFrame(rows).to_csv(out / "cifar10n_resnet.csv", index=False, float_format="%.5f")
    (out / "cifar10n_resnet.md").write_text("Reduced ResNet-18, final accuracy (%), mean [95% CI] over 5 seeds; memory shares are means over the same seeds.\n\n" + "\n".join(lines) + "\n")
    print((out / "cifar10n_resnet.md").read_text())


if __name__ == "__main__":
    main()
