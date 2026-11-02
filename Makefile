.PHONY: all test sequences temporal-split clean-processed
PY=.venv/bin/python

all:
	$(PY) run_h1.py
	$(PY) -m pytest -q

test:
	$(PY) -m pytest -q

sequences:         # F1.1: secuencias temporales en data/processed/sequences/
	$(PY) -m src.data.temporal

temporal-split:    # F1.5: split temporal en data/processed/splits/temporal/ (construye secuencias si faltan)
	$(PY) -m src.data.temporal_split

clean-processed:   # data/raw/ nunca se toca
	rm -rf data/processed
