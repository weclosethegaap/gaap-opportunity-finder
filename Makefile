PY ?= .venv/bin/python

.PHONY: ingest ingest-sample test

ingest:  ## Build data/corpus from data/opportunities.csv
	$(PY) -m scholarrag.ingest

ingest-sample:  ## Trial run on the 6-row sample sheet
	$(PY) -m scholarrag.ingest --csv data/sample_opportunities.csv

test:
	$(PY) -m pytest
