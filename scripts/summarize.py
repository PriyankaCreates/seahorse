"""Turn raw runs into tables (CSV + Markdown) and results/key_numbers.json."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from _common import RESULTS, load_json_gz
from seahorse.evaluation import average_accuracy, backward_transfer, forgetting, mean_ci, paired_test
from seahorse.methods import LABELS

BENCH_LABELS = {
    "split-mnist": "Split MNIST (class-incremental, MLP)",
    "split-fashion": "Split Fashion-MNIST (class-incremental, MLP)",
    "split-mnist-noise30": "Split MNIST, 30% label noise (class-incremental, MLP)",
    "permuted-mnist": "Permuted MNIST, 10 tasks (domain-incremental, MLP)",
    "split-mnist-rows": "Split sequential MNIST, row by row (class-incremental, LSTM)",
}
BASELINE_ROWS = ["finetune", "ewc", "er", "er-balanced", "der++", "hippo", "hippo++", "joint"]
ABLATION_ROWS = ["hippo", "hippo-no-schedule", "hippo-no-reinforcement", "hippo-no-forgetting-rule",
                 "hippo-forget-weak", "hippo-forget-consolidated", "er-balanced"]


def fmt(m, lo, hi, pct=True):
    k = 100 if pct else 1
    return f"{m * k:.1f} [{lo * k:.1f}, {hi * k:.1f}]"


def by_method(runs):
    d = defaultdict(dict)
    for r in runs:
        d[r["method"]][r["seed"]] = np.array(r["acc"], dtype=float)
    return d


def table(d, rows, refs=("er", "der++")):
    out = []
    for m in rows:
        if m not in d:
            continue
        seeds = sorted(d[m])
        accs = [average_accuracy(d[m][s]) for s in seeds]
        fg = [forgetting(d[m][s]) for s in seeds]
        row = dict(method=m, label=LABELS[m], n_seeds=len(seeds), acc=mean_ci(accs), forgetting=mean_ci(fg),
                   acc_seeds=accs)
        for ref in refs:
            if ref in d and ref != m and m != "joint":
                common = sorted(set(d[ref]) & set(seeds))
                diff, p = paired_test([average_accuracy(d[m][s]) for s in common],
                                      [average_accuracy(d[ref][s]) for s in common])
                row[f"vs_{ref}"] = (diff, p)
        out.append(row)
    return out


def to_frames(rows, refs=("er", "der++")):
    recs, md = [], []
    head = "| Method | Final accuracy (%) | Forgetting (pts) | " + " | ".join(f"vs {r.upper() if r == 'er' else 'DER++'}" for r in refs) + " |"
    md += [head, "|---|---:|---:|" + "---:|" * len(refs)]
    for r in rows:
        rec = dict(method=r["method"], acc_mean=r["acc"][0], acc_lo=r["acc"][1], acc_hi=r["acc"][2],
                   forgetting_mean=r["forgetting"][0], forgetting_lo=r["forgetting"][1], forgetting_hi=r["forgetting"][2],
                   n_seeds=r["n_seeds"])
        cells = []
        for ref in refs:
            if f"vs_{ref}" in r:
                diff, p = r[f"vs_{ref}"]
                rec[f"diff_vs_{ref}"], rec[f"p_vs_{ref}"] = diff, p
                cells.append(f"{diff * 100:+.1f} (p={p:.3f})" if not np.isnan(p) else f"{diff * 100:+.1f}")
            else:
                cells.append("")
        f = r["forgetting"]
        fcell = "" if np.isnan(f[0]) else fmt(*f)
        name = f"**{r['label']}**" if r["method"] in ("hippo", "hippo++") else r["label"]
        md.append(f"| {name} | {fmt(*r['acc'])} | {fcell} | " + " | ".join(cells) + " |")
        recs.append(rec)
    return pd.DataFrame(recs), "\n".join(md) + "\n"


def write(name, df, md):
    out = RESULTS / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False, float_format="%.5f")
    (out / f"{name}.md").write_text(md)


def main():
    key = {}
    for b in BENCH_LABELS:
        p = RESULTS / "raw" / f"main_{b}.json.gz"
        if not p.exists():
            continue
        d = by_method(load_json_gz(p))
        rows = table(d, BASELINE_ROWS)
        df, md = to_frames(rows)
        write(f"{b}_main", df, md)
        arows = table(d, ABLATION_ROWS, refs=("hippo",))
        adf, amd = to_frames(arows, refs=("hippo",))
        amd = amd.replace("vs DER++", "vs full model")
        write(f"{b}_ablations", adf, amd)
        key[b] = {r["method"]: dict(acc=r["acc"][0], acc_ci=r["acc"][1:], forgetting=r["forgetting"][0],
                                    **{k: list(v) for k, v in r.items() if k.startswith("vs_")})
                  for r in rows + arows}
    sweeps = {}
    p = RESULTS / "raw" / "buffer_sweep.json.gz"
    if p.exists():
        runs = load_json_gz(p)
        for b in ["split-mnist", "split-fashion"]:
            main = load_json_gz(RESULTS / "raw" / f"main_{b}.json.gz")
            recs = []
            for r in runs + [dict(r, kw={"buffer": 500}) for r in main]:
                if r["benchmark"] == b and r["method"] in ("er", "er-balanced", "der++", "hippo", "hippo++"):
                    recs.append(dict(method=r["method"], buffer=r["kw"]["buffer"], seed=r["seed"],
                                     acc=average_accuracy(np.array(r["acc"], float))))
            df = pd.DataFrame(recs)
            g = df.groupby(["method", "buffer"])["acc"].apply(lambda v: mean_ci(v.tolist())).unstack()
            lines = ["| Method | " + " | ".join(f"{n} traces" for n in g.columns) + " |", "|---|" + "---:|" * len(g.columns)]
            for m in ["er", "er-balanced", "der++", "hippo", "hippo++"]:
                lines.append(f"| {LABELS[m]} | " + " | ".join(fmt(*g.loc[m, n]) for n in g.columns) + " |")
            flat = pd.DataFrame([dict(method=m, buffer=n, acc_mean=v[0], acc_lo=v[1], acc_hi=v[2])
                                 for (m, n), v in g.stack().items()])
            write(f"{b}_buffer_sweep", flat, "\n".join(lines) + "\n")
            sweeps[f"{b}_buffer"] = {f"{m}@{n}": v[0] for (m, n), v in g.stack().items()}
    p = RESULTS / "raw" / "noise_sweep.json.gz"
    if p.exists():
        recs = []
        main_runs = []
        for bname, noise in [("split-mnist", 0), ("split-mnist-noise30", 30)]:
            mp = RESULTS / "raw" / f"main_{bname}.json.gz"
            if mp.exists():
                main_runs += [dict(r, noise=noise) for r in load_json_gz(mp)]
        for r in load_json_gz(p) + main_runs:
            if r["method"] in ("er", "er-balanced", "der++", "hippo", "hippo++"):
                noise = r.get("noise", int(r["benchmark"].removeprefix("split-mnist-noise")) if "noise" in r["benchmark"] else 0)
                recs.append(dict(method=r["method"], noise=noise, seed=r["seed"], acc=average_accuracy(np.array(r["acc"], float))))
        df = pd.DataFrame(recs)
        g = df.groupby(["method", "noise"])["acc"].apply(lambda v: mean_ci(v.tolist())).unstack()
        lines = ["| Method | " + " | ".join(f"{n}% noise" for n in g.columns) + " |", "|---|" + "---:|" * len(g.columns)]
        for m in ["er", "er-balanced", "der++", "hippo", "hippo++"]:
            lines.append(f"| {LABELS[m]} | " + " | ".join(fmt(*g.loc[m, n]) for n in g.columns) + " |")
        flat = pd.DataFrame([dict(method=m, noise=n, acc_mean=v[0], acc_lo=v[1], acc_hi=v[2]) for (m, n), v in g.stack().items()])
        write("split-mnist_noise_sweep", flat, "\n".join(lines) + "\n")
        sweeps["noise"] = {f"{m}@{n}": v[0] for (m, n), v in g.stack().items()}
    (RESULTS / "key_numbers.json").write_text(json.dumps(dict(main=key, sweeps=sweeps), indent=1, default=float))
    for f in sorted((RESULTS / "tables").glob("*_main.md")):
        print(f.name)
        print(f.read_text())


if __name__ == "__main__":
    main()
