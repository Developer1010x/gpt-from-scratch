# gpt-from-scratch: design

The theory is in [EXPLAINED.md](../EXPLAINED.md). This document describes how the code is organised.

## Pipeline

```mermaid
flowchart TD
    B[Book from Project Gutenberg] --> D[data.py: clean, train BPE, encode]
    D --> F[(train.bin, val.bin, tokenizer.json)]
    F --> T[train.py]
    T --> C[(out/ckpt.pt, out/log.json)]
    C --> S[sample.py]
    C --> H[bench.py]
```

## Modules (`gpt/`)

| Module | Responsibility |
|---|---|
| `tokenizer.py` | BPE merges, encoding and decoding |
| `data.py` | prepare the data and load token files |
| `model.py` | attention, MLP, blocks, the model, generation and sampling |
| `train.py` | settings, learning-rate schedule, loop and checkpoints |
| `sample.py` | load a checkpoint and generate |
| `bench.py` | time decoding |

## Choices that affect behaviour

- The tokeniser splits text into words, numbers, punctuation and spaces first; merges never cross
  these pieces.
- Token files are `uint16`, with the last 10% of tokens held out for validation.
- The input embedding and output layer share their weights.
- The KV cache grows by concatenation. Once the context is full, each step re-encodes the last
  256 tokens without reusing the cache.
- Every field of `GPTConfig` and `TrainConfig`, except the vocabulary size, is a command-line flag.

## Decisions and trade-offs

- One short novel: trains in minutes, and overfits early.
- Learned positions: simple, but the context cannot be extended after training.
- Pure Python BPE training: readable, but too slow for large corpora.
