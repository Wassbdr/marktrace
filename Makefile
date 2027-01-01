PYTHON ?= python
BENCH_ARGS ?=
SIM_ARGS ?=
INVISIBLE_WORK ?= work/round4
TRUSTMARK_STEM := $(INVISIBLE_WORK)/trustmark-decoder-128-0-1600

.DEFAULT_GOAL := help
.PHONY: help install photos corpus test test-task1 lint bench rivals weights task2 task3 showcase

help:
	@printf '%s\n' 'install test lint photos corpus bench rivals weights task2 task3 showcase'

install:
	$(PYTHON) -m pip install -r benchmarks/requirements.txt -e '.[app,onnx,dev,showcase]'
	$(PYTHON) -m playwright install chromium

test: test-task1
	cd task2_model_equality && $(PYTHON) -m pytest -q tests
	cd task3_unlearning && $(PYTHON) -m pytest -q tests

test-task1:
	PYTHONPATH=task1_watermark_localisation $(PYTHON) -m pytest -q task1_watermark_localisation/tests

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy

photos:
	$(PYTHON) benchmarks/fetch_photos.py

corpus: photos
	cd task1_watermark_localisation && $(PYTHON) -m src.invisible_corpus --work "$(INVISIBLE_WORK)" --family trustmark

bench:
	cd task1_watermark_localisation && $(PYTHON) -m src.invisible_bench --work "$(INVISIBLE_WORK)" $(BENCH_ARGS)

rivals: photos
	cd task1_watermark_localisation && $(PYTHON) -m src.invisible_rivals $(BENCH_ARGS)

weights:
	cd task1_watermark_localisation && { ls "$(INVISIBLE_WORK)"/trustmark-held-out-*.npz > /dev/null 2>&1 || $(MAKE) -C .. corpus PYTHON='$(PYTHON)'; }
	cd task1_watermark_localisation && { test -f "$(TRUSTMARK_STEM).pt" && test -f "$(TRUSTMARK_STEM).npz" || $(PYTHON) -m src.invisible_bench --work "$(INVISIBLE_WORK)" --family trustmark --model decoder --resolution 128; }
	cd task1_watermark_localisation && $(PYTHON) -m src.invisible_compare --work "$(INVISIBLE_WORK)" --maps "$(TRUSTMARK_STEM).npz"
	cd task1_watermark_localisation && $(PYTHON) -m src.invisible_product "$(TRUSTMARK_STEM).pt" "$(TRUSTMARK_STEM)-no-sam-stages.json" --resolution 128

task2:
	cd task2_model_equality && $(PYTHON) -m simlab.run $(SIM_ARGS)

task3:
	cd task3_unlearning && $(PYTHON) -m simlab.refit $(SIM_ARGS)

showcase:
	PYTHON='$(PYTHON)' bash showcase/make_showcase.sh
