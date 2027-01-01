"""Real human label noise: split CIFAR-10 trained on CIFAR-10N annotations (Wei et al., 2022).

Label sets: clean (CIFAR-10's own labels), aggre (majority of 3 annotators, 9% wrong),
random1 (one annotator, 17% wrong), worse (40% wrong). Small CNN, buffer 1,000 images,
3 seeds (10 for DER++ and Seahorse + DER++). The hippocampal settings are the ones tuned on MNIST validation data, not retuned.
Each run is saved as it finishes (results/raw/cifar10n_runs/), so an interrupted
run resumes where it stopped. Writes results/raw/cifar10n.json.gz.
"""
from __future__ import annotations

import json

from concurrent.futures import ProcessPoolExecutor, as_completed

from _common import RESULTS, WORKERS, _job, load_json_gz, save_json_gz

SEEDS = [0, 1, 2]
LABEL_SETS = ["worse", "random1", "aggre", "clean"]
METHODS = ["hippo++", "der++", "hippo", "er", "finetune", "joint"]
EXTRA_SEEDS = [3, 4, 5, 6, 7, 8, 9]  # the headline pair (DER++ vs Seahorse + DER++) gets 10 seeds
EXTRA_METHODS = ["hippo++", "der++"]


def main():
    tuning = json.loads((RESULTS / "tuning.json").read_text())
    jobs = [(f"split-cifar10n-{ls}", m, s, dict(buffer=1000, hippo_params=tuning["hippo"]), False)
            for ls in LABEL_SETS for s in SEEDS for m in METHODS]
    jobs += [(f"split-cifar10n-{ls}", m, s, dict(buffer=1000, hippo_params=tuning["hippo"]), False)
             for ls in LABEL_SETS for s in EXTRA_SEEDS for m in EXTRA_METHODS]
    parts = RESULTS / "raw" / "cifar10n_runs"
    parts.mkdir(parents=True, exist_ok=True)
    name = lambda j: f"{j[0]}_{j[1]}_s{j[2]}.json.gz"  # noqa: E731
    # Restore per-run files from the committed bundle, so a fresh clone does not retrain.
    bundle = RESULTS / "raw" / "cifar10n.json.gz"
    if bundle.exists():
        for r in load_json_gz(bundle):
            f = parts / f"{r['benchmark']}_{r['method']}_s{r['seed']}.json.gz"
            if not f.exists():
                save_json_gz(r, f)
    todo = [j for j in jobs if not (parts / name(j)).exists()]
    print(f"{len(jobs) - len(todo)} of {len(jobs)} runs already done", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(_job, j): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            save_json_gz(r, parts / name(futs[f]))
            print(f"[{i}/{len(todo)}] {r['benchmark']:<24} {r['method']:<9} seed {r['seed']}  {r['seconds']:.0f}s", flush=True)
    save_json_gz([load_json_gz(parts / name(j)) for j in jobs], RESULTS / "raw" / "cifar10n.json.gz")


if __name__ == "__main__":
    main()
