.PHONY: all test sequences clean-processed
PY=.venv/bin/python

all:
	$(PY) run_h1.py
	$(PY) -m pytest -q

test:
	$(PY) -m pytest -q

sequences:         # F1.1: secuencias temporales en data/processed/sequences/
	$(PY) -m src.data.temporal

clean-processed:   # data/raw/ nunca se toca
	rm -rf data/processed
