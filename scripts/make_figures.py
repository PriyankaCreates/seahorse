"""All figures except the headline. Reads results/raw and results/tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from _common import FIGURES, RESULTS, load_json_gz
from seahorse.evaluation import average_accuracy, mean_ci
from seahorse.methods import LABELS
from seahorse.plots import COLORS, MARKERS, TEXT2, plt, save

BENCH_SHORT = {"split-mnist": "Split MNIST", "split-fashion": "Split Fashion", "split-mnist-noise30": "Split MNIST\n30% label noise",
               "permuted-mnist": "Permuted MNIST", "split-mnist-rows": "Split sequential\nMNIST (LSTM)"}
REPLAY = ["er", "er-balanced", "der++", "hippo", "hippo++"]


def forgetting_curves():
    runs = load_json_gz(RESULTS / "raw" / "main_split-mnist.json.gz")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for m in ["finetune", "ewc", "er", "der++", "hippo", "hippo++"]:
        cs = [np.array(r["curve"]) for r in runs if r["method"] == m]
        n = min(len(c) for c in cs)
        steps = cs[0][:n, 0]
        acc = np.stack([c[:n, 1] for c in cs])
        ax.plot(steps, 100 * acc.mean(0), color=COLORS[m], label=LABELS[m], lw=1.6)
    bounds = np.cumsum(np.ceil(np.array([12665, 12089, 11263, 12183, 11800]) / 32))  # MNIST train images per task
    for b in bounds[:-1]:
        ax.axvline(b, color=TEXT2, ls=":", lw=1)
    for i, (lo, hi) in enumerate(zip(np.r_[0, bounds[:-1]], bounds)):
        ax.text((lo + hi) / 2, 101, f"task {i + 1}", ha="center", va="bottom", fontsize=8, color=TEXT2)
    ax.set_ylim(0, 108)
    ax.set_xlabel("training step (one pass over the stream, 32 new images per step)")
    ax.set_ylabel("accuracy on task 1 (digits 0/1), %")
    ax.set_title("Forgetting curve of the first task as later tasks arrive (split MNIST, mean of 5 seeds)", loc="left")
    ax.legend(ncol=3, fontsize=8, loc="lower left")
    save(fig, FIGURES / "forgetting_curves.png")


def benchmarks():
    rows = []
    for b in BENCH_SHORT:
        df = pd.read_csv(RESULTS / "tables" / f"{b}_main.csv")
        df["bench"] = b
        rows.append(df)
    df = pd.concat(rows)
    methods = ["finetune", "ewc", *REPLAY]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    w = 0.11
    for i, m in enumerate(methods):
        d = df[df.method == m].set_index("bench").loc[list(BENCH_SHORT)]
        x = np.arange(len(BENCH_SHORT)) + (i - (len(methods) - 1) / 2) * w
        ax.bar(x, 100 * d.acc_mean, w, color=COLORS[m], label=LABELS[m],
               yerr=[100 * (d.acc_mean - d.acc_lo), 100 * (d.acc_hi - d.acc_mean)], error_kw=dict(lw=0.8, ecolor=TEXT2))
    j = df[df.method == "joint"].set_index("bench").loc[list(BENCH_SHORT)]
    for k, v in enumerate(j.acc_mean):
        ax.hlines(100 * v, k - 0.42, k + 0.42, color="#191919", ls="--", lw=1)
    ax.set_xticks(np.arange(len(BENCH_SHORT)))
    ax.set_xticklabels(BENCH_SHORT.values())
    ax.set_ylabel("final average accuracy, %")
    ax.set_ylim(0, 100)
    ax.set_title("Final accuracy over all tasks (buffer 500 traces; bars: 95% CI over 5 seeds; dashed: joint training)", loc="left")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    save(fig, FIGURES / "benchmarks.png")


def sweep(name, xcol, xlabel, title, out, ax=None):
    df = pd.read_csv(RESULTS / "tables" / name)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.6, 4))
    for m in REPLAY:
        d = df[df.method == m].sort_values(xcol)
        ax.plot(d[xcol], 100 * d.acc_mean, color=COLORS[m], marker=MARKERS[m], label=LABELS[m], mec="white")
        ax.fill_between(d[xcol], 100 * d.acc_lo, 100 * d.acc_hi, color=COLORS[m], alpha=0.12, lw=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("final average accuracy, %")
    ax.set_title(title, loc="left")
    if own:
        ax.legend(fontsize=8)
        save(fig, FIGURES / out)
    return ax


def buffer_sweeps():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, b in zip(axes, ["split-mnist", "split-fashion"]):
        sweep(f"{b}_buffer_sweep.csv", "buffer", "memory size (stored images)", BENCH_SHORT[b].replace("\n", " "), None, ax)
        ax.set_xscale("log")
        ax.set_xticks([200, 500, 1000, 2000])
        ax.set_xticklabels(["200", "500", "1000", "2000"])
    axes[0].legend(fontsize=8)
    save(fig, FIGURES / "buffer_sweep.png")


def noise():
    sweep("split-mnist_noise_sweep.csv", "noise", "training labels flipped within each task, %",
          "Split MNIST with label noise", "noise_sweep.png")


def memory_diag():
    p = RESULTS / "raw" / "memory_diagnostic.json.gz"
    if not p.exists():
        return
    runs = load_json_gz(p)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m in ["er", "er-balanced", "hippo"]:
        tr = [np.array(r["trace"]) for r in runs if r["method"] == m]
        n = min(len(t) for t in tr)
        y = 100 * np.stack([t[:n, 1] for t in tr])
        ax.plot(tr[0][:n, 0], y.mean(0), color=COLORS[m], label=LABELS[m])
        ax.fill_between(tr[0][:n, 0], y.min(0), y.max(0), color=COLORS[m], alpha=0.12, lw=0)
    ax.axhline(30, color=TEXT2, ls=":", lw=1)
    ax.text(50, 31, "noise rate of the stream", color=TEXT2, fontsize=8)
    ax.set_ylim(0, 40)
    ax.set_xlabel("training step")
    ax.set_ylabel("mislabelled images in memory, %")
    ax.set_title("What the memory keeps (30% label noise, 5 seeds)", loc="left")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, FIGURES / "memory_contents.png")


def replay_spacing():
    runs = load_json_gz(RESULTS / "raw" / "main_split-mnist.json.gz")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m in ["er-balanced", "hippo"]:
        shares = []
        for r in runs:
            if r["method"] == m and r["extra"].get("replay_by_task"):
                rb = np.array(r["extra"]["replay_by_task"], float)
                shares.append(rb[:, 0] / rb.sum(1).clip(1))
        n = min(len(s) for s in shares)
        s = np.stack([x[:n] for x in shares]).mean(0)
        k = 50
        sm = np.convolve(s, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(len(sm)) + k, 100 * sm, color=COLORS[m], label=LABELS[m])
    ax.set_xlabel("training step")
    ax.set_ylabel("share of replay spent on task 1, %")
    ax.set_title("Where replay goes (split MNIST, 5 seeds)", loc="left")
    ax.legend(fontsize=8)
    save(fig, FIGURES / "replay_share.png")


if __name__ == "__main__":
    for f in [forgetting_curves, benchmarks, buffer_sweeps, noise, memory_diag, replay_spacing]:
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
