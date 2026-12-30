"""How sensitive is Seahorse to its own settings? One setting changed at a time around the
tuned values (growth 2, schedule floor 1, forget after 3 failed recalls, halve on failure),
for Seahorse + DER++ on clean and 30%-noise split MNIST, 5 test seeds.
Writes results/tables/sensitivity.* and figures/sensitivity.png.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _common import FIGURES, RESULTS, run_resumable

GRID = {"grow": [1.25, 1.5, 2.0, 3.0, 4.0], "eps": [0.1, 0.3, 1.0, 3.0], "fail_streak": [1, 2, 3, 4, 5],
        "lapse": [0.25, 0.5, 0.75], "buffer": [200, 500, 1000]}
BENCHES = ["split-mnist", "split-mnist-noise30"]
SEEDS = range(5)


def main():
    from seahorse.evaluation import average_accuracy, mean_ci
    from seahorse.plots import COLORS, TEXT2, plt, save
    tuned = json.loads((RESULTS / "tuning.json").read_text())["hippo"]
    jobs = []
    for key, vals in GRID.items():
        for v in vals:
            hp = dict(tuned)
            kw = dict(buffer=500)
            if key == "buffer":
                kw["buffer"] = v
            else:
                hp[key] = v
            kw["hippo_params"] = hp
            kw["tag"] = f"{key}{v}"
            for b in BENCHES:
                for s in SEEDS:
                    jobs.append((b, "hippo++", s, kw, False))
    runs = run_resumable(jobs, RESULTS / "raw" / "sensitivity_runs", "sensitivity", keep_curve=False)
    rows = []
    for j, r in zip(jobs, runs):
        key = next(k for k in GRID if j[3]["tag"].startswith(k))
        val = float(j[3]["tag"][len(key):])
        rows.append(dict(setting=key, value=val, benchmark=j[0], seed=j[2], acc=average_accuracy(np.array(r["acc"], float))))
    df = pd.DataFrame(rows)
    g = df.groupby(["setting", "value", "benchmark"])["acc"].apply(lambda v: mean_ci(v.tolist())).reset_index()
    g[["acc_mean", "acc_lo", "acc_hi"]] = pd.DataFrame(g.acc.tolist(), index=g.index)
    g = g.drop(columns="acc")
    out = RESULTS / "tables"
    g.to_csv(out / "sensitivity.csv", index=False, float_format="%.5f")
    lines = ["| Setting | Value | Clean split MNIST | 30% label noise |", "|---|---:|---:|---:|"]
    tuned_vals = {"grow": tuned["grow"], "eps": tuned["eps"], "fail_streak": tuned["fail_streak"], "lapse": 0.5, "buffer": 500}
    for key in GRID:
        for v in GRID[key]:
            c = g[(g.setting == key) & (g.value == v)]
            cells = [f"{100 * c[c.benchmark == b].acc_mean.iloc[0]:.1f} [{100 * c[c.benchmark == b].acc_lo.iloc[0]:.1f}, {100 * c[c.benchmark == b].acc_hi.iloc[0]:.1f}]" for b in BENCHES]
            mark = " (tuned)" if float(v) == float(tuned_vals[key]) else ""
            lines.append(f"| {key} | {v}{mark} | " + " | ".join(cells) + " |")
    (out / "sensitivity.md").write_text("Seahorse + DER++, final accuracy (%), mean [95% CI] over 5 seeds; one setting changed at a time.\n\n" + "\n".join(lines) + "\n")
    print((out / "sensitivity.md").read_text())

    labels = {"grow": "stability growth on recall", "eps": "replay schedule floor", "fail_streak": "failed recalls before forgetting",
              "lapse": "stability cut on failure", "buffer": "memory size"}
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), sharey=True)
    for ax, key in zip(axes, GRID):
        for b, col, lab in [("split-mnist", COLORS["der++"], "clean"), ("split-mnist-noise30", COLORS["hippo++"], "30% noise")]:
            c = g[(g.setting == key) & (g.benchmark == b)].sort_values("value")
            ax.plot(c.value, 100 * c.acc_mean, marker="o", color=col, label=lab, mec="white")
            ax.fill_between(c.value, 100 * c.acc_lo, 100 * c.acc_hi, color=col, alpha=0.15, lw=0)
        ax.axvline(tuned_vals[key], color=TEXT2, ls=":", lw=1)
        ax.set_xlabel(labels[key], fontsize=9)
        if key in ("eps", "buffer", "grow"):
            ax.set_xscale("log")
        ax.set_xticks(GRID[key])
        ax.set_xticklabels([f"{v:g}" for v in GRID[key]], fontsize=8)
        ax.minorticks_off()
    axes[0].set_ylabel("final accuracy, %")
    axes[0].legend(fontsize=8)
    save(fig, FIGURES / "sensitivity.png")


if __name__ == "__main__":
    main()
