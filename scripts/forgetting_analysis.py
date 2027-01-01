"""Why does Seahorse help on noisy streams? Track which stored images each memory forgets.

For every forgotten (evicted) image we know whether its label was wrong and why it was
forgotten. Seahorse's rule forgets an image after repeated failed recall, or else the most
consolidated one; we measure how often the first kind is mislabelled, against the stream's
noise rate, and how many mislabelled images each memory holds at the end.

Synthetic noise: split MNIST at 10% and 30%, 5 seeds. Real noise: CIFAR-10N random1 and
worst label sets, 3 seeds. Writes results/raw/forgetting.json.gz, results/tables/forgetting.*,
figures/forgetting.png.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from _common import FIGURES, RESULTS, WORKERS, _job, load_json_gz, save_json_gz

METHODS = ["er", "er-balanced", "der++", "hippo", "hippo++"]


def jobs(tuning):
    hp = tuning["hippo"]
    js = [(f"split-mnist-noise{p}", m, s, dict(buffer=500, hippo_params=hp), False)
          for p in (10, 30) for m in METHODS for s in range(5)]
    js += [(f"split-cifar10n-{ls}", m, s, dict(buffer=1000, hippo_params=hp), False)
           for ls in ("random1", "worse") for m in ("der++", "hippo++") for s in range(3)]
    return js


def summarise(runs):
    from seahorse.methods import LABELS
    rows = []
    for r in runs:
        ev = r["extra"]["evictions"]
        tot = sum(c for _, _, c in ev)
        fail = sum(c for reason, _, c in ev if reason == "failing")
        fail_noisy = sum(c for reason, n, c in ev if reason == "failing" and n)
        rows.append(dict(benchmark=r["benchmark"], method=r["method"], seed=r["seed"],
                         stream_noise=r["extra"]["stream_noise_rate"],
                         final_memory_mislabelled=r["extra"]["final_noisy_share"],
                         share_forgotten_for_failing=fail / max(1, tot),
                         failing_precision=(fail_noisy / fail) if fail else np.nan, evictions=tot))
    df = pd.DataFrame(rows)
    g = df.groupby(["benchmark", "method"]).mean(numeric_only=True).reset_index()
    out = RESULTS / "tables"
    g.to_csv(out / "forgetting.csv", index=False, float_format="%.4f")
    names = {"split-mnist-noise10": "MNIST, 10% flips", "split-mnist-noise30": "MNIST, 30% flips",
             "split-cifar10n-random1": "CIFAR-10N, one annotator", "split-cifar10n-worse": "CIFAR-10N, worst labels"}
    lines = ["| Stream | Method | Stream noise | Mislabelled in final memory | Share of forgetting triggered by failed recall | Mislabelled among those |",
             "|---|---|---:|---:|---:|---:|"]
    for b in names:
        for _, r in g[g.benchmark == b].iterrows():
            f1 = "" if np.isnan(r.failing_precision) else f"{100 * r.share_forgotten_for_failing:.0f}%"
            f2 = "" if np.isnan(r.failing_precision) else f"{100 * r.failing_precision:.0f}%"
            lines.append(f"| {names[b]} | {LABELS[r.method]} | {100 * r.stream_noise:.1f}% | "
                         f"{100 * r.final_memory_mislabelled:.1f}% | {f1} | {f2} |")
    (out / "forgetting.md").write_text("Means over seeds (5 on MNIST, 3 on CIFAR-10N). The other methods forget at random within the reservoir or the largest class.\n\n" + "\n".join(lines) + "\n")
    print((out / "forgetting.md").read_text())
    return g


def plot(g):
    from seahorse.methods import LABELS
    from seahorse.plots import COLORS, TEXT2, plt, save
    order = [("split-mnist-noise10", "MNIST\n10% flips"), ("split-mnist-noise30", "MNIST\n30% flips"),
             ("split-cifar10n-random1", "CIFAR-10N\none annotator"), ("split-cifar10n-worse", "CIFAR-10N\nworst labels")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(order))
    noise = np.array([g[g.benchmark == b].stream_noise.mean() for b, _ in order])
    ax = axes[0]
    prec = np.array([g[(g.benchmark == b) & (g.method == "hippo++")].failing_precision.mean() for b, _ in order])
    ax.bar(x - 0.18, 100 * noise, 0.36, color="#c9c9c9", label="mislabelled share of the stream")
    ax.bar(x + 0.18, 100 * prec, 0.36, color=COLORS["hippo++"], label="mislabelled share of images Seahorse forgets\nafter repeated failed recall")
    ax.set_xticks(x)
    ax.set_xticklabels([t for _, t in order], fontsize=8)
    ax.set_ylabel("%")
    ax.set_ylim(0, 128)
    ax.set_title("(a)", loc="left")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    ax = axes[1]
    w = 0.2
    for i, m in enumerate(["er", "der++", "hippo", "hippo++"]):
        vals = np.array([g[(g.benchmark == b) & (g.method == m)].final_memory_mislabelled.mean() for b, _ in order])
        ax.bar(x + (i - 1.5) * w, 100 * vals, w, color=COLORS[m], label=LABELS[m])
    for j, v in enumerate(noise):
        ax.hlines(100 * v, j - 0.45, j + 0.45, color=TEXT2, ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([t for _, t in order], fontsize=8)
    ax.set_ylabel("mislabelled images in the final memory, %")
    ax.set_title("(b)", loc="left")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, FIGURES / "forgetting.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args()
    raw = RESULTS / "raw" / "forgetting_runs"
    raw.mkdir(parents=True, exist_ok=True)
    tuning = json.loads((RESULTS / "tuning.json").read_text())
    js = jobs(tuning)
    name = lambda j: f"{j[0]}_{j[1]}_s{j[2]}.json.gz"  # noqa: E731
    # Restore per-run files from the committed bundle, so a fresh clone does not retrain.
    bundle = RESULTS / "raw" / "forgetting.json.gz"
    if bundle.exists():
        for r in load_json_gz(bundle):
            f = raw / f"{r['benchmark']}_{r['method']}_s{r['seed']}.json.gz"
            if not f.exists():
                save_json_gz(r, f)
    if not a.summarise_only:
        todo = [j for j in js if not (raw / name(j)).exists()]
        print(f"{len(js) - len(todo)} of {len(js)} runs already done", flush=True)
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            futs = {ex.submit(_job, j): j for j in todo}
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                r = {k: v for k, v in r.items() if k != "curve"}
                r["extra"] = {k: r["extra"][k] for k in ("evictions", "final_noisy_share", "stream_noise_rate", "evicted")}
                save_json_gz(r, raw / name(futs[f]))
                print(f"[{i}/{len(todo)}] {r['benchmark']:<24} {r['method']:<12} seed {r['seed']}", flush=True)
    runs = [load_json_gz(raw / name(j)) for j in js if (raw / name(j)).exists()]
    save_json_gz(runs, RESULTS / "raw" / "forgetting.json.gz")
    plot(summarise(runs))


if __name__ == "__main__":
    main()
