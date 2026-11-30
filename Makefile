# Prefer the project virtualenv when it exists; fall back to system python3.
PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := src

# The pinned scientific stack needs Python >= 3.12 (numpy 2.5.1 and scipy
# 1.18.0 both declare it). A bare `python3` is frequently older -- macOS still
# ships 3.9 -- and pip then fails with "no matching distribution found for
# pandas==3.0.5", which points at the wrong thing entirely. Check first and say
# what is actually wrong. Override with:  make setup PYTHON=python3.12
PYTHON ?= python3
MIN_PY := 3.12

.PHONY: setup fetch freeze test check-python artefacts check-manuscript verify verify-public

check-python:
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 12) else 1)' \
	  || { \
	    echo ""; \
	    echo "ERROR: '$(PYTHON)' is $$($(PYTHON) -c 'import sys;print("%d.%d"%sys.version_info[:2])'), but the pinned"; \
	    echo "       dependencies require Python >= $(MIN_PY) (numpy 2.5.1, scipy 1.18.0)."; \
	    echo ""; \
	    echo "       Re-run with a newer interpreter, for example:"; \
	    echo "           make setup PYTHON=python3.12"; \
	    echo ""; \
	    exit 1; \
	  }

setup: check-python
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

fetch:
	$(PY) -m atlas.fetch_mavedb --config config/assays.yaml

freeze:
	$(PY) -m atlas.mapping

test:
	$(PY) -m pytest tests/ -q

# Rehash every delivered figure and table into manifests/artefacts.json. Run
# after a rebuild; `make test` then fails if anything drifts from the record.
artefacts:
	$(PY) -m atlas.artefact_manifest --write

# Does every number of the manuscript and of S1 Text have its source, and is
# every sentence of the abstract, author summary, results and discussion bound to
# what it rests on? The gate reads the text under manuscript/, the derived
# quantities, Tables 1 and 2 and their keys tables, and the contexts in
# config/manuscript_contexts.yaml; the claims are config/manuscript_claims.yaml.
# Neither reads a score matrix or calls a service.
check-manuscript:
	$(PY) -m atlas.number_gate
	$(PY) -m atlas.manuscript_claims

# Everything a delivered artefact has to satisfy: the tests, the record of the
# delivered figures and tables, the number gate and the claims.
verify: test
	$(PY) -m atlas.artefact_manifest --check
	$(PY) -m atlas.number_gate
	$(PY) -m atlas.manuscript_claims

# What a reader without an AlphaGenome key can check (CONVENTIONS.md rule 7): every analysis
# run again on the public score tables, each output compared with the delivered one (the
# rows of a withheld predictor counted as not recomputed). Meant for an extracted release
# archive, where only the public tables are; see atlas.verify_public.
verify-public:
	$(PY) -m atlas.verify_public
