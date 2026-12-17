# Everything below runs on a laptop with the standard library only, except `make ml-tests`.
PY ?= python3

.PHONY: install test tables check-data ml-tests all quantization

install:           ## editable install (core, no dependencies)
	$(PY) -m pip install -e .

install-ml:        ## + torch, transformers, peft... to train and test the models
	$(PY) -m pip install -e ".[ml]"

test:              ## unit tests (standard library); the torch tests are skipped when torch is missing
	$(PY) -m unittest discover -s tests -v

tables:            ## recompute every table of the paper from the shipped hypotheses
	$(PY) -m transaljam score --out results/tables/ood_table.tsv --latex results/tables/ood.tex
	$(PY) -m transaljam arabic-report --out results/tables/arabic_report.tsv --latex results/tables/arabic.tex

check-tables:      ## fail if the shipped tables differ from the recomputed ones
	$(PY) -m transaljam score --check

check-data:        ## the data files are the ones of the paper (sizes, checksums, no overlap)
	cd data && sha256sum -c SHA256SUMS

ml-tests:          ## torch tests (model shapes, a 4-line training step)
	$(PY) -m unittest discover -s tests -p "test_ml_*.py" -v

all: test check-data check-tables

quantization:      ## recompute the error rates of the quantisation table from its stored hypotheses
	$(PY) -m transaljam quantization --rescore
