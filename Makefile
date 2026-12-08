UV     ?= uv
PY     := $(UV) run python
BOOK   := https://www.gutenberg.org/cache/epub/1342/pg1342.txt

.PHONY: setup data train sample bench test lint clean

setup:            ## create .venv and install deps (torch, numpy, pytest, ruff)
	$(UV) sync --python 3.12

data/raw.txt:
	mkdir -p data
	curl -fsSL -o $@ $(BOOK)

data: data/raw.txt  ## download Pride and Prejudice, train tokenizer, write token files
	$(PY) -m gpt.data

train: data/train.bin  ## train the default ~3.5M-param model (~9 min on an M4)
	$(PY) -m gpt.train

data/train.bin:
	$(MAKE) data

sample:           ## generate text from out/ckpt.pt
	$(PY) -m gpt.sample

bench:            ## tokens/sec with vs without KV cache (MPS if available, then CPU)
	$(PY) -m gpt.bench
	$(PY) -m gpt.bench --device cpu

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

clean:
	rm -rf out .pytest_cache .ruff_cache
