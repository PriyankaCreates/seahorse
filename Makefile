PY ?= python3

.PHONY: install test data tune run diagnose summary figures paper synthetic all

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

paper:             ## research note -> paper/research_note.pdf (needs pandoc + LibreOffice)
	cd paper && pandoc research_note.md -o research_note.docx --resource-path=.:.. && \
	soffice --headless --convert-to pdf research_note.docx >/dev/null

synthetic:         ## 1-minute end-to-end dry run on synthetic images, no download
	$(PY) scripts/tune.py --quick
	$(PY) scripts/run_benchmarks.py --quick

all: test data tune run diagnose summary figures
