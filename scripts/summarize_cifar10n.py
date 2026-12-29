"""Tables and figure for the CIFAR-10N real-noise study (results/raw/cifar10n.json.gz)."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from _common import FIGURES, RESULTS, load_json_gz
from seahorse.evaluation import average_accuracy, forgetting, mean_ci, paired_test
from seahorse.methods import LABELS
from seahorse.plots import COLORS, MARKERS, TEXT, plt, save

SETS = [("clean", "Original labels", 0.0), ("aggre", "Aggregate (3 annotators)", 9.0),
        ("random1", "One annotator", 17.2), ("worse", "Worst of 3 annotators", 40.2)]
ORDER = ["finetune", "er", "der++", "hippo", "hippo++", "joint"]


def main():
    runs = load_json_gz(RESULTS / "raw" / "cifar10n.json.gz")
    acc = defaultdict(dict)
    fg = defaultdict(dict)
    for r in runs:
        ls = r["benchmark"].removeprefix("split-cifar10n-")
        a = np.array(r["acc"], float)
        acc[(ls, r["method"])][r["seed"]] = average_accuracy(a)
        fg[(ls, r["method"])][r["seed"]] = forgetting(a)
    recs, lines = [], []
    lines.append("| Labels (share wrong) | " + " | ".join(LABELS[m].replace(" (ours)", "") for m in ORDER) + " |")
    lines.append("|---|" + "---:|" * len(ORDER))
    key = {}
    for ls, name, pct in SETS:
        cells = []
        for m in ORDER:
            v = [acc[(ls, m)][s] for s in sorted(acc[(ls, m)])]
            mm, lo, hi = mean_ci(v)
            recs.append(dict(label_set=ls, noise_pct=pct, method=m, acc_mean=mm, acc_lo=lo, acc_hi=hi,
                             forgetting=float(np.nanmean(list(fg[(ls, m)].values()))), n_seeds=len(v),
                             acc_seeds=json.dumps([round(x, 4) for x in v])))
            cells.append(f"{100 * mm:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]")
        lines.append(f"| {name} ({pct:.0f}%) | " + " | ".join(cells) + " |")
        seeds = sorted(set(acc[(ls, 'hippo++')]) & set(acc[(ls, 'der++')]))
        seeds_er = sorted(set(acc[(ls, 'hippo')]) & set(acc[(ls, 'er')]))
        key[ls] = {
            "hippo++_vs_der++": paired_test([acc[(ls, 'hippo++')][s] for s in seeds], [acc[(ls, 'der++')][s] for s in seeds]),
            "hippo_vs_er": paired_test([acc[(ls, 'hippo')][s] for s in seeds_er], [acc[(ls, 'er')][s] for s in seeds_er]),
            "wins_hippo++_over_der++": int(sum(acc[(ls, 'hippo++')][s] > acc[(ls, 'der++')][s] for s in seeds)),
            "n_seeds": len(seeds),
        }
    df = pd.DataFrame(recs)
    out = RESULTS / "tables"
    df.to_csv(out / "cifar10n.csv", index=False, float_format="%.5f")
    diff = ["", "| Labels | Seahorse + DER++ minus DER++ (pts) | Seahorse minus ER (pts) |", "|---|---:|---:|"]
    for ls, name, pct in SETS:
        k = key[ls]
        d1, p1 = k["hippo++_vs_der++"]
        d2, p2 = k["hippo_vs_er"]
        diff.append(f"| {name} ({pct:.0f}%) | {100 * d1:+.1f} (p={p1:.2f}, better on {k['wins_hippo++_over_der++']}/{k['n_seeds']} seeds) | {100 * d2:+.1f} (p={p2:.2f}) |")
    (out / "cifar10n.md").write_text("\n".join(lines) + "\n" + "\n".join(diff) + "\n")
    (RESULTS / "key_numbers_cifar10n.json").write_text(json.dumps(key, indent=1, default=float))
    print((out / "cifar10n.md").read_text())

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for m in ["er", "der++", "hippo", "hippo++"]:
        d = df[df.method == m].sort_values("noise_pct")
        ax.plot(d.noise_pct, 100 * d.acc_mean, color=COLORS[m], marker=MARKERS[m], ms=7, mec="white", label=LABELS[m])
        if m in ("der++", "hippo++"):  # bands only for the headline pair, to keep the chart readable
            ax.fill_between(d.noise_pct, 100 * d.acc_lo, 100 * d.acc_hi, color=COLORS[m], alpha=0.13, lw=0)
    j = df[df.method == "joint"].sort_values("noise_pct")
    ax.plot(j.noise_pct, 100 * j.acc_mean, color=TEXT, ls="--", lw=1.2, label=LABELS["joint"])
    ax.set_xticks([s[2] for s in SETS])
    ax.set_xticklabels(["0%\noriginal", "9%\naggregate", "17%\none annotator", "40%\nworst"], fontsize=8)
    ax.set_xlabel("share of training labels that human annotators got wrong (CIFAR-10N)")
    ax.set_ylabel("final accuracy over all 10 classes, %")
    ax.set_title("Split CIFAR-10 with real human label noise", loc="left", pad=16)
    ax.text(0.0, 1.01, "CNN, 1,000 stored images, one pass; band = 95% CI over 5 seeds (DER++ and Seahorse + DER++)",
            transform=ax.transAxes, fontsize=7.5, color="#666666")
    ax.legend(fontsize=8)
    save(fig, FIGURES / "cifar10n.png")


if __name__ == "__main__":
    main()
