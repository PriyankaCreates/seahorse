"""figures/headline.png: the main finding on one chart."""
from __future__ import annotations

import numpy as np
import pandas as pd

from _common import FIGURES, RESULTS, load_json_gz
from seahorse.methods import LABELS
from seahorse.plots import COLORS, MARKERS, TEXT, TEXT2, plt, save

REPLAY = ["er", "der++", "hippo", "hippo++"]
df = pd.read_csv(RESULTS / "tables" / "split-mnist_noise_sweep.csv")
diag = load_json_gz(RESULTS / "raw" / "memory_diagnostic.json.gz")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axes[0]
for m in REPLAY:
    d = df[df.method == m].sort_values("noise")
    ax.plot(d.noise, 100 * d.acc_mean, color=COLORS[m], marker=MARKERS[m], ms=7, mec="white", label=LABELS[m])
    ax.fill_between(d.noise, 100 * d.acc_lo, 100 * d.acc_hi, color=COLORS[m], alpha=0.13, lw=0)
ax.set_xticks([0, 10, 30, 50])
ax.set_xlabel("training labels flipped within each task, %")
ax.set_ylabel("final accuracy over all 10 digits, %")
ax.set_title("Accuracy after all five tasks", loc="left")
ax.legend(fontsize=8.5, loc="lower left")

ax = axes[1]
for m in ["er", "hippo"]:
    tr = [np.array(r["trace"]) for r in diag if r["method"] == m]
    n = min(len(t) for t in tr)
    y = 100 * np.stack([t[:n, 1] for t in tr])
    ax.plot(tr[0][:n, 0], y.mean(0), color=COLORS[m], label=LABELS[m])
    ax.fill_between(tr[0][:n, 0], y.min(0), y.max(0), color=COLORS[m], alpha=0.13, lw=0)
ax.axhline(30, color=TEXT2, ls=":", lw=1.2)
ax.text(40, 31.2, "30% of the stream is mislabelled", color=TEXT2, fontsize=8)
ax.set_ylim(0, 40)
ax.set_xlabel("training step")
ax.set_ylabel("mislabelled images in the memory, %")
ax.set_title("What the memory holds at 30% noise", loc="left")
ax.legend(fontsize=8.5, loc="lower right")

fig.suptitle(
    "Forgetting the memories that never consolidate keeps a continual learner accurate on a noisy stream\n"
    "Split MNIST, class-incremental, 500 stored images, one pass; band = 95% CI over 5 seeds (right: range over seeds)",
    x=0.01, ha="left", fontsize=10.5, color=TEXT, y=1.04)
save(fig, FIGURES / "headline.png")
