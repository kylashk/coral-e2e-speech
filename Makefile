PY ?= .venv/bin/python

.PHONY: setup corpus vocab probes compile report

setup:
	python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt

setup-pi:
	python3 -m venv .venv && .venv/bin/pip install -r requirements-pi.txt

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

encoders:
	$(PY) tools/export_encoder.py --config single_tpu --chunk-frames 16
	$(PY) tools/export_encoder.py --config dual_tpu --chunk-frames 16 --split-after 4
	./tools/compile_encoders.sh
	$(PY) tools/report_encoders.py

budget:
	$(PY) tools/budget.py

test:
	$(PY) -m pytest tests -q

m0b-report:
	$(PY) tools/report_m0b.py

train:
	$(PY) tools/train.py --resume

overfit-check:
	$(PY) tools/overfit_check.py

quantization-gap:
	$(PY) tools/quantization_gap.py

librispeech:
	$(PY) tools/fetch_librispeech.py train-clean-100
	$(PY) tools/fetch_librispeech.py dev-clean
	$(PY) tools/build_asr_tokenizer.py
