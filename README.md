# gpt-from-scratch

A small GPT-style language model built end to end in PyTorch: my own byte-level BPE
tokeniser, a decoder-only transformer with hand-written causal attention, a training loop,
and KV-cache inference with a benchmark. It trains on *Pride and Prejudice* (Project
Gutenberg, public domain) in under 10 minutes on an Apple M4 laptop.

The goal is understanding, not scale: every component is short enough to read in one
sitting, and the tests check the properties that matter (causality, cache correctness,
lossless tokenisation). See **[EXPLAINED.md](EXPLAINED.md)** for a step-by-step walkthrough
of the maths and code.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and `curl`. Runs on Apple Silicon (MPS) or CPU.

```bash
make setup    # uv sync: Python 3.12, torch, numpy, pytest, ruff
make data     # download the book, train a 1024-token BPE, write data/{train,val}.bin
make train    # train the ~3.5M-param model, checkpoint to out/ckpt.pt (~9 min on M4/MPS)
make sample   # generate text (temperature 0.8, top-p 0.9)
make bench    # tokens/sec with vs without KV cache, on MPS and on CPU
make test     # pytest
make lint     # ruff check + ruff format --check
```

Every config field is a CLI flag, e.g.
`uv run python -m gpt.train --n-layer 6 --max-iters 2000 --device cpu`, and
`uv run python -m gpt.sample --prompt "Mr. Darcy" --top-k 50 --temperature 1.0`.

## Architecture

```
 text ──► byte-level BPE (vocab 1024) ──► token ids (B, T)
                                              │
              token embedding (1024×256) + learned position embedding (256×256)
                                              │
              ┌───────────────────────────────▼───────────────────────────────┐
              │  Block × 4                                                     │
              │    x = x + Proj(CausalSelfAttention(LayerNorm(x)))   4 heads   │
              │    x = x + Linear(GELU(Linear(LayerNorm(x))))        256→1024→256
              └───────────────────────────────┬───────────────────────────────┘
                                              │
                                     final LayerNorm
                                              │
              LM head (256→1024), weight-tied to the token embedding
                                              │
                         logits (B, T, 1024) ──► cross-entropy / sampling
```

| | |
|---|---|
| Parameters | 3,487,232 (weight tying saves 262,144) |
| Layers / heads / width | 4 / 4 / 256 (head dim 64) |
| Context | 256 tokens |
| Norm | pre-LayerNorm |
| Attention | explicit `softmax(QKᵀ/√d + mask)·V`; optional `F.scaled_dot_product_attention` path, tested equal |
| Positions | learned absolute embeddings |

## Results

All numbers below are from real runs on an Apple M4 (macOS, PyTorch 2.15, MPS backend).

**Data** (`make data`): 728,714 characters → 259,143 tokens (2.85 bytes/token). The
tokeniser trained in 15.3 s. Split: first 90% train (233,229 tokens), last 10% validation
(25,914 tokens).

**Training** (`make train`, defaults: batch 32 × 256 tokens, AdamW lr 1e-3, 100-step
warmup, cosine to 1e-4, 1200 steps, dropout 0.1). Wall time 537 s.

| iter | train loss | val loss |
|-----:|-----------:|---------:|
| 0 | 6.9823 | 6.9819 |
| 200 | 3.8080 | 3.9214 |
| 400 | 3.3911 | 3.6145 |
| 600 | 2.9794 | 3.3936 |
| 800 | 2.6616 | 3.3027 |
| 1000 | 2.4359 | 3.2751 |
| 1200 | 2.3097 | 3.2716 |

Iteration 0 sits at ln(1024) = 6.93, as expected for a uniform guess. Validation loss
flattens after ~1000 steps while train loss keeps falling: the model has started to
memorise a 233k-token training set (see limitations).

**Sample** (`make sample`, seed 0, temperature 0.8, top-p 0.9, prompt in bold):

> **It is a truth universally acknowledged**; and if you
> had such a man who has done me, the socious affair as you have turned on
> the success of real powering you and holding it.”
>
> “I assure you,” replied Wickham, after a second time, “that can be
> nothing to acquainted with your feelings, and that your disposition would not be
> sil to these object of your decorren.”
>
> “You must be fortween yourself, I do not
> to have justice. My put upon my opinion interference.”

It has learned the dialogue format, character names and the period register; it has not
learned to make sense. That is about what 3.5M parameters and one novel can do.

**KV-cache benchmark** (`make bench`: batch 1, 16-token prompt, 240 greedy new tokens,
median of 3 runs):

| device | without KV cache | with KV cache | speedup | outputs identical |
|---|---:|---:|---:|:---:|
| MPS (M4 GPU) | 288.6 tok/s | 357.6 tok/s | 1.24× | yes |
| CPU (M4) | 270.5 tok/s | 1232.0 tok/s | 4.55× | yes |

Why is the GPU gain so small? At batch 1 with a 3.5M-parameter model, each decode step is
a few dozen tiny kernels; on MPS the per-step cost is dominated by kernel launch and
synchronisation overhead, not arithmetic, so removing the redundant work barely shows.
On CPU, where per-op overhead is low, compute dominates and the cache's asymptotic win
(O(N²) vs O(N³) attention work over N tokens) shows up clearly. The gap would grow with
longer contexts and bigger models on both devices.

## Repository layout

```
gpt/
  tokenizer.py   byte-level BPE: train, encode, decode, save/load
  data.py        strip Gutenberg header/footer, train tokenizer, write uint16 token files
  model.py       GPTConfig, attention (explicit + SDPA, KV cache), MLP, Block, GPT, sampling
  train.py       TrainConfig, warmup+cosine LR, AdamW, grad clipping, eval, checkpointing, CLI
  sample.py      load checkpoint (weights_only) and generate
  bench.py       tokens/sec with vs without KV cache
docs/            requirements and design
tests/
  test_tokenizer.py   round trips (incl. unicode/emoji), merge order, early stop, save/load
  test_model.py       shapes, weight tying, causal mask (perturbation + gradient),
                      explicit attention == SDPA, KV cache == full forward,
                      cached == uncached generation, top-k/top-p, LR schedule,
                      overfit-one-batch
```

## Limitations

- **Tiny data, early overfitting.** One 730 KB novel. Val loss bottoms out around 3.27
  while train loss keeps going down; the checkpoint keeps the best-val weights. More
  text would help far more than more steps.
- **Context is capped at 256 tokens.** Learned absolute position embeddings cannot
  extrapolate; generation past the window slides it and re-encodes (cache is rebuilt).
  RoPE would be the next step.
- **Simple KV cache.** Keys and values are grown with `torch.cat` every step (an O(S)
  copy) rather than written into a preallocated buffer. Fine at 256 tokens; a real
  server would preallocate or page the cache.
- **Tokeniser training is pure Python**: it recounts all pairs every merge, which is
  O(merges × corpus). 15 s here; it would not scale to gigabytes. The pre-tokenizer
  regex uses ASCII letter classes (stdlib `re` has no `\p{L}`), so non-English words are
  split more coarsely, though they still round-trip exactly.
- **No performance tricks**: fp32 only, no mixed precision, no `torch.compile`,
  single device, batch-1 benchmark.
- **Benchmark numbers are one machine, one run of `make bench`**; expect some variance.

## Documentation

- [Requirements](docs/REQUIREMENTS.md)
- [Design](docs/DESIGN.md)
- [Explained](EXPLAINED.md)

## Data source

*Pride and Prejudice* by Jane Austen, Project Gutenberg eBook #1342, public domain in
the US. The text is downloaded at build time (not redistributed in this repo), and the
Gutenberg licence header and footer are stripped by `gpt/data.py`.
