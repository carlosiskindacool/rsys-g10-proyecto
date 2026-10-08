.PHONY: all test clean-processed
PY=.venv/bin/python

all:
	$(PY) run_h1.py
	$(PY) -m pytest -q

test:
	$(PY) -m pytest -q

clean-processed:   # data/raw/ nunca se toca
	rm -rf data/processed
