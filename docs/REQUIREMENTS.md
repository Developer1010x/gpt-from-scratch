# gpt-from-scratch: requirements

This document describes what the project does.

## Purpose

To build a small GPT-style language model end to end, including its tokeniser, training loop and
KV-cache inference, in code short enough to read.

## Users

- Someone learning how a GPT works.
- Someone who wants to train a small model on a laptop.

## Functional requirements

| ID | The code must | Where |
|---|---|---|
| F1 | train, save, load, encode and decode with a byte-level BPE tokeniser | `gpt/tokenizer.py` |
| F2 | download one book, remove the Gutenberg header and footer, and write token files | `Makefile`, `gpt/data.py` |
| F3 | provide a decoder-only transformer with causal attention and a KV cache | `gpt/model.py` |
| F4 | train it and keep the checkpoint with the lowest validation loss | `gpt/train.py` |
| F5 | generate text with temperature, top-k and top-p | `gpt/model.py`, `gpt/sample.py` |
| F6 | compare decoding speed with and without the cache | `gpt/bench.py` |

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | Encoding then decoding returns the original text | `tests/test_tokenizer.py` |
| N2 | A position cannot see later positions | `tests/test_model.py` |
| N3 | Cached and uncached generation give the same tokens | `tests/test_model.py`, and `gpt/bench.py` before it reports |
| N4 | Loading a checkpoint does not unpickle arbitrary objects | `gpt/sample.py` uses `weights_only=True` |

## Environment

Python 3.12 or later, installed through `uv`, and `curl`. Apple MPS is used when available,
otherwise the CPU; `--device` overrides this.

## Out of scope

- Large datasets and models.
- Mixed precision, `torch.compile` and multiple devices.
- Contexts longer than 256 tokens with the default settings.
