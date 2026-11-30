PY ?= .venv/bin/python
Q ?= free summer programs for a 15 year old interested in medicine
EVAL_ARGS ?=

.PHONY: ingest ingest-sample index search draft-questions eval eval-full serve test

ingest:  ## Build data/corpus from data/opportunities.csv
	$(PY) -m scholarrag.ingest

ingest-sample:  ## Trial run on the 6-row sample sheet
	$(PY) -m scholarrag.ingest --csv data/sample_opportunities.csv

index:  ## Chunk + embed the corpus into data/index
	$(PY) -m scholarrag.retrieval.build

search:  ## Compare retrieval modes: make search Q="your question"
	$(PY) -m scholarrag.retrieval.search --compare "$(Q)"

draft-questions:  ## Draft eval/questions.jsonl with Claude (costs API calls; needs_review: true)
	$(PY) -m scholarrag.eval.draft --yes

eval:  ## Retrieval-only eval (recall@5, MRR) for every config. Free.
	$(PY) -m scholarrag.eval.run --retrieval-only $(EVAL_ARGS)

eval-full:  ## + generation, faithfulness judge, citations (costs API calls)
	$(PY) -m scholarrag.eval.run --yes $(EVAL_ARGS)

serve:  ## API on :8000 (no access log: it would record client IPs)
	$(PY) -m uvicorn scholarrag.api.app:app --host 0.0.0.0 --port 8000 --no-access-log

test:
	$(PY) -m pytest
