PY ?= .venv/bin/python
Q ?= free summer programs for a 15 year old interested in medicine
EVAL_ARGS ?=

.PHONY: board board-sample board-preview check-links ingest ingest-sample index search draft-questions eval eval-full serve test

board:  ## Free opportunity board: data/opportunities.csv -> site/data/opportunities.json + OPPORTUNITIES.md
	$(PY) -m scholarrag.board.export

board-sample:  ## Board from the 4-program sample sheet (marked as a preview)
	$(PY) -m scholarrag.board.export --csv data/board_sample.csv --sample

board-preview:  ## Open http://localhost:8765 to see the board
	$(PY) -m http.server 8765 --directory site --bind 127.0.0.1

check-links:  ## Fresh check of every official link on the board (also runs weekly on GitHub)
	$(PY) -m scholarrag.board.check_links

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
