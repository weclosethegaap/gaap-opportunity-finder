PY ?= .venv/bin/python
Q ?= free summer programs for a 15 year old interested in medicine

.PHONY: ingest ingest-sample index search test

ingest:  ## Build data/corpus from data/opportunities.csv
	$(PY) -m scholarrag.ingest

ingest-sample:  ## Trial run on the 6-row sample sheet
	$(PY) -m scholarrag.ingest --csv data/sample_opportunities.csv

index:  ## Chunk + embed the corpus into data/index
	$(PY) -m scholarrag.retrieval.build

search:  ## Compare retrieval modes: make search Q="your question"
	$(PY) -m scholarrag.retrieval.search --compare "$(Q)"

test:
	$(PY) -m pytest
