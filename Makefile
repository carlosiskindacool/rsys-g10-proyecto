.PHONY: all test
PY=.venv/bin/python
all:
	$(PY) -m scripts.run_all
	$(PY) -m pytest -q
test:
	$(PY) -m pytest -q
