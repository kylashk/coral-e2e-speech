PY := .venv/bin/python

.PHONY: setup corpus vocab probes compile report

setup:
	python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt

corpus:
	$(PY) tools/fetch_corpus.py

vocab: corpus
	$(PY) tools/vocab_coverage.py
	$(PY) tools/train_tokenizer.py

probes:
	$(PY) tools/build_probes.py

compile: probes
	./tools/compile_probes.sh

report:
	$(PY) tools/parse_probe_reports.py

verify-devices:
	$(PY) tools/verify_devices.py
