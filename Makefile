PY ?= python3

.PHONY: install test data tune run diagnose summary figures paper synthetic cifar10n studies robustness tables reproduce all

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

data:              ## MNIST + Fashion-MNIST (~41 MB), checksummed
	$(PY) scripts/download_data.py

tune:              ## pick settings on a validation split, never the test set (~4 min on 4 cores)
	$(PY) scripts/tune.py

run:               ## 5 benchmarks x 13 methods x 5 seeds, plus buffer and noise sweeps (~35 min on 4 cores)
	$(PY) scripts/run_benchmarks.py

diagnose:          ## what each memory keeps under label noise (~2 min)
	$(PY) scripts/diagnose_memory.py

summary:
	$(PY) scripts/summarize.py

figures:
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_headline.py

paper:             ## research note -> paper/research_note.pdf (needs pandoc + a LaTeX install)
	cd paper && pandoc research_note.md -o research_note.pdf --pdf-engine=pdflatex -V documentclass=article \
	  -V fontsize=11pt -V geometry:margin=1in -N --columns=200 --include-in-header latex-header.tex --resource-path=.:..

cifar10n:          ## real human label noise: split CIFAR-10 on CIFAR-10N labels (~3 h on 4 cores)
	$(PY) scripts/download_data.py --cifar
	$(PY) scripts/run_cifar10n.py
	$(PY) scripts/summarize_cifar10n.py

studies:           ## follow-up studies (needs make cifar10n first; ~2 h on 4 cores)
	$(PY) scripts/forgetting_analysis.py
	$(PY) scripts/run_ablations_cost.py
	$(PY) scripts/run_sensitivity.py
	$(PY) scripts/run_harder_streams.py

robustness:        ## purification rules, CIFAR-100N, reduced ResNet-18 (~6 h on 4 cores)
	$(PY) scripts/run_purification_baselines.py
	$(PY) scripts/run_cifar100n.py
	$(PY) scripts/run_resnet.py

tables:            ## rebuild every table and figure from the saved results in results/raw, no training (~3 min)
	$(PY) scripts/summarize.py
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_headline.py
	$(PY) scripts/summarize_cifar10n.py
	$(PY) scripts/forgetting_analysis.py
	$(PY) scripts/run_ablations_cost.py
	$(PY) scripts/run_sensitivity.py
	$(PY) scripts/run_harder_streams.py
	$(PY) scripts/run_purification_baselines.py
	$(PY) scripts/run_cifar100n.py
	$(PY) scripts/run_resnet.py

reproduce:         ## every experiment from scratch, then every table, figure and the research note (~12 h on 4 cores)
	$(MAKE) test data tune run diagnose summary figures cifar10n
	$(MAKE) studies robustness tables paper

synthetic:         ## 1-minute end-to-end dry run on synthetic images, no download
	$(PY) scripts/tune.py --quick
	$(PY) scripts/run_benchmarks.py --quick

all: test data tune run diagnose summary figures
