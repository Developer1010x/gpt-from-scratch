# How this GPT works: a walkthrough

This document explains every moving part of the repo, in the order data flows
through it: text → tokens → embeddings → transformer blocks → logits → loss →
gradient step, and then generation. Each section points at the code that implements it.

---

## 1. Tokenisation and byte-level BPE (`gpt/tokenizer.py`)

A neural net consumes integers, not strings. A tokeniser maps text to a sequence of
integer ids and back.

**Why bytes?** UTF-8 encodes any string as a sequence of bytes (values 0–255). If the
base vocabulary is those 256 bytes, every possible input, including emoji, Chinese and
typos, can be encoded. There is no "unknown token". That is what "byte-level" means.

**Why BPE?** Bytes alone make sequences long (one token per character in English), and
attention cost grows with sequence length. Byte Pair Encoding (BPE) compresses by learning
frequent chunks:

1. Start with each training chunk as a list of byte ids, e.g. `" the"` → `[32, 116, 104, 101]`.
2. Count every adjacent pair across the corpus, weighted by how often the chunk occurs.
3. Take the most frequent pair, say `(116, 104)` = `"th"`, and assign it a new id `256`.
4. Replace every occurrence of that pair with `256`. Now `" the"` → `[32, 256, 101]`.
5. Repeat until the vocabulary hits the target size (1024 here → 768 merges).

Later merges build on earlier ones: `(256, 101)` = `"the"`, then `(32, 257)` = `" the"`.
The learned **merge list, in order**, is the whole tokeniser. The file `tokenizer.json`
is just that list.

**Encoding** new text replays the merges: for each chunk, repeatedly find the adjacent pair
with the *lowest merge rank* (earliest learned) and merge it, until no learned pair remains.
Applying merges in training order is what makes encoding deterministic and consistent
with training.

**Decoding** is trivial: each id maps to a byte string (`vocab[256] = b"th"`), concatenate
the bytes and UTF-8 decode. A model can emit a sequence that ends halfway through a
multi-byte character, so decode uses `errors="replace"` rather than crashing.

**Pre-tokenisation.** Before BPE, a regex splits text into words, numbers, punctuation
runs and whitespace (`SPLIT_PATTERN`). Merges never cross those boundaries, so you never
get tokens like `"dog."` or `"e t"`, and the vocabulary is spent on reusable pieces. A
leading space is attached to words (`" the"`), which is why GPT tokens often start with
a space.

On Pride and Prejudice with 1024 tokens, the result is about 2.85 bytes per token, a
2.85× shorter sequence than raw bytes.

---

## 2. Embeddings (`GPT.__init__`, `GPT.forward` in `gpt/model.py`)

- **Token embedding** `tok_emb`: a `(V, C)` table, one learned `C`-dimensional vector per
  token id. Lookup is just row indexing.
- **Position embedding** `pos_emb`: a `(block_size, C)` table, one vector per position
  0..255. Attention itself is permutation-invariant (it sees a *set* of vectors), so
  without this the model could not tell "dog bites man" from "man bites dog".
- The input to the first block is `tok_emb[idx] + pos_emb[positions]`, shape `(B, T, C)`.

This repo uses **learned absolute positions** (GPT-2 style). Modern models use **RoPE**,
which rotates Q and K by a position-dependent angle so that the dot product depends on
*relative* distance. RoPE extrapolates better to longer contexts; learned positions are
simpler and fine at this scale.

**Weight tying.** The output layer `lm_head` maps a `C`-vector to `V` logits, which is a
`(V, C)` matrix, the same shape as `tok_emb`. We share one tensor for both
(`self.lm_head.weight = self.tok_emb.weight`). Intuition: a token's input vector and the
direction that predicts it should be similar. It saves `V × C` parameters (262k here) and
usually improves small models.

---

## 3. Attention, step by step (`CausalSelfAttention`)

Input `x`: `(B, T, C)`. With `C = 256` and `H = 4` heads, each head has `D = 64` dims.

**Step 1: project to queries, keys, values.** One linear layer produces all three:
`q, k, v = x W_qkv` split into three `(B, T, C)` tensors. Intuition:
- **Query** "what am I looking for?"
- **Key** "what do I contain?"
- **Value** "what do I hand over if selected?"

**Step 2: split into heads.** Reshape `(B, T, C)` → `(B, H, T, D)`. Each head runs
attention independently on its own 64-dim subspace, so different heads can track
different relations (previous word, matching quote, subject of the sentence…).

**Step 3: scores.** `scores = q @ kᵀ / √D`, shape `(B, H, T, T)`. Entry `[i, j]` is how
much token `i` wants to attend to token `j`.

*Why divide by √D?* If q and k have unit-variance components, their dot product over D
dimensions has variance D. Large scores push softmax into a near one-hot regime where
gradients vanish. Dividing by √D keeps the variance at ~1.

**Step 4: causal mask.** A language model predicts token `i+1` from tokens `0..i`, so
position `i` must not see `j > i`. We build a lower-triangular boolean matrix and set
disallowed scores to `-inf`:

```
          keys →   0     1     2     3
query 0        [ s00  -inf  -inf  -inf ]
query 1        [ s10   s11  -inf  -inf ]
query 2        [ s20   s21   s22  -inf ]
query 3        [ s30   s31   s32   s33 ]
```

`exp(-inf) = 0`, so after softmax those positions get exactly zero weight. Because the
mask hides the future, a single forward pass over T tokens yields T training examples
(predict token 1 from 0, token 2 from 0..1, …): that is why GPT training is so
efficient.

With a KV cache the query count `T` can be smaller than the key count `S`; the code uses
`tril(diagonal=S - T)` so that query `i` (absolute position `S-T+i`) still sees exactly
keys `0..S-T+i`.

**Step 5: softmax and mix values.** `weights = softmax(scores, dim=-1)`; each row sums
to 1. `y = weights @ v` gives `(B, H, T, D)`: each token's output is a weighted average
of the value vectors it attends to.

**Step 6: merge heads.** Transpose back and reshape to `(B, T, C)`, then apply the output
projection `proj` so the heads' outputs can be mixed.

The test `test_explicit_attention_matches_sdpa` checks that this hand-written version
gives the same logits as PyTorch's fused `F.scaled_dot_product_attention` (up to float
rounding). `test_attention_gradient_is_causal` checks that the gradient of output `t`
with respect to inputs after `t` is exactly zero.

**Cost:** the score matrix is `T × T` per head, so attention is **O(T² · C)** time and
**O(T²)** memory per layer. That quadratic is why context length is expensive and why
FlashAttention (which never materialises the full T×T matrix) matters.

---

## 4. The block: MLP, residuals, pre-norm (`Block`, `MLP`)

```
x = x + Attention(LayerNorm(x))
x = x + MLP(LayerNorm(x))          MLP = Linear(C→4C) → GELU → Linear(4C→C)
```

- **Attention mixes information *across* positions; the MLP processes each position
  independently.** Most parameters live in the MLP (8C² vs 4C² for attention).
- **Residual connections** (`x + f(x)`) give gradients a straight path from the loss to
  every layer. Each block only has to learn a *correction* to the running representation
  (the "residual stream"). Without them deep nets are very hard to train.
- **LayerNorm** rescales each token vector to zero mean / unit variance (then a learned
  gain and bias), keeping activations in a stable range.
- **Pre-norm vs post-norm.** The original Transformer normalised *after* the residual
  add (`LN(x + f(x))`). That puts a normalisation on the main gradient path, and deep
  post-norm models need careful LR warmup to not diverge. Pre-norm (`x + f(LN(x))`)
  leaves the residual path an identity, so gradients flow cleanly; it is what GPT-2 and
  nearly every modern LLM use. The cost is that the residual stream grows in magnitude,
  hence the final `ln_f` before the output head.
- **Init detail:** the projections that write into the residual stream (`*.proj`) are
  initialised with std `0.02/√(2·n_layer)`, so the sum of 2·n_layer residual additions
  does not blow up the variance at the start of training.

---

## 5. Loss, the training loop and LR schedule (`gpt/train.py`)

**Objective.** For each position, the model outputs logits over the vocabulary; loss is
cross-entropy against the actual next token, averaged over all `B × T` positions. Targets
are simply the inputs shifted left by one (`get_batch`). A model that guesses uniformly
scores `ln(V) = ln(1024) ≈ 6.93`, which is exactly where training starts.

**One step:**

1. Sample `batch_size` random windows of `block_size + 1` tokens.
2. Forward → loss.
3. `zero_grad`, `loss.backward()` (autograd computes ∂loss/∂every parameter).
4. **Gradient clipping** (`clip_grad_norm_(…, 1.0)`): if the global gradient norm exceeds
   1.0, scale all gradients down. Prevents one bad batch from causing a huge update.
5. **AdamW** step. Adam keeps running averages of the gradient (momentum) and of its square
   (per-parameter scale), so every parameter gets an adaptive step size. The "W" means
   weight decay is *decoupled*: weights are shrunk directly rather than through the
   gradient. We decay only 2-D matrices; decaying biases and LayerNorm gains brings no
   benefit and can hurt. `betas=(0.9, 0.95)` is the usual LLM setting (faster-adapting
   second moment than the default 0.999).

**Learning-rate schedule (`lr_at`):**

```
lr
1e-3 |    ____
     |   /    ‾‾--.__
     |  /            ‾-._
     | /                 ‾-.__
1e-4 |/                       ‾‾‾
     +---------------------------- iter
      warmup     cosine decay
      (100)                    (1200)
```

- **Warmup:** at step 0 Adam's moment estimates are poor and the network is random, so
  large steps can wreck it. Ramp linearly from ~0 to the peak over 100 steps.
- **Cosine decay** to `min_lr`: big steps early to make progress, small steps late to
  settle into a minimum rather than bouncing around it.

**Evaluation and checkpointing.** Every 200 steps we average loss over 20 random batches
from *both* train and validation splits (`estimate_loss`, with `model.eval()` to disable
dropout and `torch.no_grad()` to skip autograd). The checkpoint is saved only when
validation loss improves, which acts as early stopping. The gap between train and val
loss is the overfitting signal; with ~233k training tokens and 3.5M parameters it opens
quickly.

**Dropout** (0.1) randomly zeroes activations during training, a regulariser that
slows overfitting on a small dataset.

---

## 6. Generation and why the KV cache helps (`GPT.generate`)

Generation is a loop: run the model, take the logits for the last position, pick a
token, append it, repeat.

**Without a cache**, step `t` re-runs the entire model over all `t` tokens so far, even
though the keys and values for tokens `0..t-1` are identical to the previous step (the
causal mask guarantees earlier positions never depend on later ones). Per step:
attention costs O(t²·C) and the linear layers O(t·C²). Generating N tokens costs
**O(N³·C + N²·C²)** total.

**With a KV cache**, each layer stores the K and V tensors it has already computed. A new
step feeds only the newest token: compute its q, k, v (O(C²)), append k and v to the
cache, and attend the single query against all t cached keys (O(t·C)). Per step that is
O(t·C + C²), so N tokens cost **O(N²·C + N·C²)**: one power of N cheaper.

Trade-off: memory. The cache holds `2 × n_layer × B × S × C` numbers. For big models this
dominates serving memory, which is why serving systems use paged KV caches (vLLM),
grouped-query attention (fewer K/V heads), and cache quantisation.

Two details in this implementation:
- The prompt is processed in one forward pass ("prefill"), then decoding feeds one token
  at a time ("decode"). Prefill is compute-bound; decode is memory-bandwidth-bound.
- Learned positions only go up to `block_size`. When the cache is full, `generate` drops
  the cache and re-encodes the last `block_size` tokens (a sliding window), which is what
  the no-cache path does every step anyway.

`test_kv_cache_forward_matches_full_forward` and
`test_generate_with_and_without_cache_identical` prove the cache changes speed, not
output. `make bench` measures the speedup on real hardware.

---

## 7. Sampling methods (`sample_next`)

Given logits `z` for the next token:

- **Greedy** (`temperature=0`): `argmax z`. Deterministic, but tends to loop
  ("the the the…") because it always takes the safest path.
- **Temperature**: sample from `softmax(z / τ)`. `τ < 1` sharpens the distribution
  (more conservative), `τ > 1` flattens it (more random). `τ → 0` approaches greedy.
- **Top-k**: keep only the `k` highest logits, set the rest to `-inf`, renormalise,
  sample. Cuts off the long tail of junk tokens, but a fixed `k` is too many when the
  model is confident and too few when it is not.
- **Top-p (nucleus)**: sort tokens by probability and keep the smallest set whose
  cumulative probability reaches `p` (e.g. 0.9). The candidate set adapts: one token when
  the model is sure, many when it is not. Implementation: sort, cumulative sum, drop a
  token if the tokens ranked above it already cover `p`, scatter the mask back to the
  original order.

They compose: temperature first, then top-k, then top-p, then `torch.multinomial`.

---

## 8. Guided tour of the files

| File | What to read for |
|------|------------------|
| `gpt/tokenizer.py` | `train` (pair counting and merging loop), `_encode_chunk` (replaying merges by rank), `save`/`load` (the merge list *is* the model). |
| `gpt/data.py` | Strips the Gutenberg licence header/footer, trains the tokeniser, encodes the book, writes `train.bin`/`val.bin` as `uint16` (vocab < 65536). Last 10% of the book is validation, so val text is genuinely unseen. |
| `gpt/model.py` | `GPTConfig`; `CausalSelfAttention` (explicit attention + optional SDPA + KV cache); `MLP`; `Block` (pre-norm residual); `GPT` (embeddings, tying, init, forward, `generate`); `sample_next`. |
| `gpt/train.py` | `TrainConfig`; `lr_at` (warmup + cosine); `get_batch`; `estimate_loss`; `configure_optimizer` (decay groups); `train` (the loop); `parse_args` (every dataclass field becomes a CLI flag). |
| `gpt/sample.py` | Loads a checkpoint with `weights_only=True` (no arbitrary unpickling) and generates text. |
| `gpt/bench.py` | Times greedy decoding with and without the cache, syncs the MPS queue before reading the clock, reports the median of N runs, and refuses to print numbers if the two outputs differ. |
| `tests/` | Tokeniser round trips (incl. unicode/emoji), merge order, save/load; output shapes; weight tying; causality via both perturbation and gradients; explicit vs SDPA; cache vs no-cache (logits and generated tokens); sampling filters; LR schedule; overfitting a single batch (the classic "can it learn at all" smoke test). |

---

## 9. Interview questions and answers

**1. Why divide attention scores by √d_k?**
The dot product of two random d-dim vectors with unit-variance entries has variance d.
Without scaling, scores grow with head size, softmax saturates to near one-hot, and its
gradients become tiny. Dividing by √d keeps score variance ~1.

**2. How does the causal mask work, and why does it make training efficient?**
Scores for future positions are set to −∞ before softmax, giving them zero weight. Since
no position can see the future, one forward pass over T tokens gives T valid
next-token predictions at once: T training signals per sequence, computed in parallel.

**3. What is a KV cache and what does it cost?**
It stores each layer's keys and values for past tokens so decoding computes q/k/v only
for the new token. It turns per-step work from O(t²) attention + O(t) MLP passes into
O(t) + O(1), at the cost of memory ∝ layers × context × hidden size × batch. At scale,
KV memory, not weights, often limits batch size; hence GQA/MQA, paged attention and
KV quantisation.

**4. Prefill vs decode: why do they behave differently on hardware?**
Prefill processes many tokens at once: big matrix multiplies, compute-bound. Decode
processes one token per sequence: every weight is read from memory to do a tiny
matrix-vector product, so it is memory-bandwidth-bound. That is why batching many users'
decode steps together (continuous batching) is so important for throughput.

**5. Pre-norm vs post-norm?**
Post-norm puts LayerNorm on the residual path, which interferes with gradient flow in
deep stacks and needs careful warmup. Pre-norm normalises only the branch input, keeping
the residual path an identity; it trains stably at depth. Most modern LLMs use pre-norm
(often RMSNorm instead of LayerNorm).

**6. Why BPE instead of characters or whole words?**
Characters make sequences long (attention is quadratic in length). Whole words make a
huge vocabulary and cannot represent unseen words. BPE sits between: frequent words
become single tokens, rare words split into subwords, and byte-level BPE can encode any
input with no unknown token.

**7. Why warmup and cosine decay?**
Early on, Adam's moment estimates are unreliable and the model is random, so large steps
can diverge; warmup ramps the LR. Cosine decay takes large steps while far from a minimum
and small steps near the end to converge rather than oscillate.

**8. What does weight tying do, and why does it help?**
It shares the input embedding matrix with the output projection. It removes V·C
parameters and adds an inductive bias that tokens used similarly are embedded similarly.
It especially helps small models, where the embedding is a large share of parameters.

**9. Temperature vs top-k vs top-p?**
Temperature rescales logits to sharpen or flatten the whole distribution. Top-k keeps a
fixed number of candidates. Top-p keeps the smallest set covering probability p, so the
candidate count adapts to the model's confidence. Common practice: moderate temperature
plus top-p.

**10. Your val loss is rising while train loss falls. What do you do?**
That is overfitting: the model is memorising the training set. Options: more data (the
best fix), stop early at the best val checkpoint (this repo does), more dropout or weight
decay, a smaller model, or fewer epochs. Also check the split is not leaking (train and
val from different parts of the text) and that val is evaluated in `eval()` mode.

**Bonus, infrastructure-flavoured: how many parameters, and how much memory to train?**
Per layer ≈ 12·C² (4C² attention, 8C² MLP). Here 4 · 12 · 256² ≈ 3.1M, plus 0.26M token
and 0.07M position embeddings ≈ 3.5M. Training with AdamW in fp32 needs ~16 bytes per
parameter (weights 4, grads 4, two Adam moments 8) plus activations; for 3.5M params that
is ~56 MB before activations. The same arithmetic for a 7B model gives ~112 GB, which is
why large-model training needs sharding (ZeRO/FSDP) and mixed precision.
