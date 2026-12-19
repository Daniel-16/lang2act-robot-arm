# Reproduce every number in the README from a clean clone.
#
#   make install     create .venv and install the package
#   make test        the test suite (no GL, no network)
#   make reproduce   every table that does not need a language model
#   make studies     the runs that do need one (hours on CPU; cached, resumable)
#
# MUJOCO_GL=egl is set for the targets that render. Headless runs without
# --viewer or --video need no GL at all.

PY      := ./.venv/bin/python
PIP     := ./.venv/bin/pip
RESULTS := results
export MUJOCO_GL ?= egl

.PHONY: all install test lint typecheck reproduce studies figures paper clean-results freeze help

help:
	@grep -E '^[a-z-]+:' Makefile | sed 's/:.*//' | tr '\n' ' '; echo

install:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	@echo "Optional extras: pip install -e '.[video]' '.[voice]' '.[vision]' '.[anthropic]'"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

typecheck:
	$(PY) -m mypy src/lang2act || true

# ---------------------------------------------------------------------------
# Everything reproducible without a language model. ~15 minutes on four cores.
# ---------------------------------------------------------------------------
reproduce: test
	@echo "== Phase 1 gate: IK accuracy =="
	$(PY) -m lang2act.cli ik-test --points 20 --seed 2
	@echo "== v1 frozen set, mock control, 3 seeds =="
	$(PY) -m lang2act.eval --seeds 3 --quiet --out $(RESULTS) --run-id v1-mock-oracle
	@echo "== v2 set, mock control, 1 seed -- shows v1 has saturated =="
	$(PY) -m lang2act.eval --commands eval/commands_v2.yaml --seeds 1 --quiet \
		--out $(RESULTS) --run-id v2-mock-oracle
	@echo "== perception: oracle vs vision =="
	$(PY) -m lang2act.eval --seeds 1 --compare-perception --quiet \
		--out $(RESULTS) --run-id perception-mock
	@echo "== robustness sweeps =="
	for axis in lighting depth_noise rgb_noise camera_jitter; do \
		$(PY) -m lang2act.eval --category simple --seeds 1 --sweep $$axis --quiet \
			--out $(RESULTS) --run-id sweep-$$axis ; \
	done
	@echo "== pose accuracy table =="
	$(PY) -m lang2act.report pose --seeds 8 --out $(RESULTS)/pose-accuracy.md
	@echo
	@echo "Tables written under $(RESULTS)/."

figures:  ## publication figures (SVG + PDF) that need no language model
	MUJOCO_GL=egl $(PY) scripts/figures.py

paper:    ## build the preprint PDF (two pdflatex passes, no bibtex)
	cd paper && pdflatex -interaction=nonstopmode lang2act-preprint.tex >/dev/null \
	         && pdflatex -interaction=nonstopmode lang2act-preprint.tex >/dev/null
	@echo "wrote paper/lang2act-preprint.pdf"

studies:
	./scripts/run_studies.sh

freeze:
	$(PIP) freeze > requirements.lock.txt
	@echo "wrote requirements.lock.txt"

clean-results:
	rm -rf $(RESULTS)/*/ $(RESULTS)/*.md
