import math

import pytest
import torch

from gpt.model import GPT, GPTConfig, sample_next
from gpt.train import TrainConfig, lr_at

CFG = GPTConfig(vocab_size=97, block_size=32, n_layer=2, n_head=4, n_embd=32, dropout=0.0)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def test_shapes_and_loss(model):
    x = torch.randint(0, CFG.vocab_size, (3, 16))
    logits, loss, cache = model(x, targets=x)
    assert logits.shape == (3, 16, CFG.vocab_size)
    assert len(cache) == CFG.n_layer
    assert cache[0][0].shape == (3, CFG.n_head, 16, CFG.n_embd // CFG.n_head)
    # An untrained model should be close to uniform: loss ~ ln(V).
    assert abs(loss.item() - math.log(CFG.vocab_size)) < 0.5


def test_weight_tying(model):
    assert model.lm_head.weight is model.tok_emb.weight


def test_causal_mask_future_tokens_do_not_affect_past(model):
    x = torch.randint(0, CFG.vocab_size, (1, 20))
    y = x.clone()
    y[0, 10:] = torch.randint(0, CFG.vocab_size, (10,))  # change only the future
    lx, _, _ = model(x)
    ly, _, _ = model(y)
    torch.testing.assert_close(lx[:, :10], ly[:, :10])
    assert not torch.allclose(lx[:, 10:], ly[:, 10:])


def test_attention_gradient_is_causal(model):
    # d(output at position t) / d(input at position > t) must be exactly zero.
    attn = model.blocks[0].attn
    x = torch.randn(1, 8, CFG.n_embd, requires_grad=True)
    out, _ = attn(x)
    out[0, 3].sum().backward()
    assert torch.all(x.grad[0, 4:] == 0)
    assert torch.any(x.grad[0, :4] != 0)


def test_explicit_attention_matches_sdpa(model):
    x = torch.randint(0, CFG.vocab_size, (2, 24))
    model.set_sdpa(False)
    ref, _, _ = model(x)
    model.set_sdpa(True)
    fused, _, _ = model(x)
    model.set_sdpa(False)
    torch.testing.assert_close(ref, fused, atol=1e-5, rtol=1e-4)


def test_kv_cache_forward_matches_full_forward(model):
    x = torch.randint(0, CFG.vocab_size, (2, 20))
    full, _, _ = model(x)
    _, _, cache = model(x[:, :12])  # prefill
    steps = []
    for t in range(12, 20):  # then one token at a time
        logits, _, cache = model(x[:, t : t + 1], cache=cache)
        steps.append(logits)
    torch.testing.assert_close(torch.cat(steps, dim=1), full[:, 12:], atol=1e-5, rtol=1e-4)


def test_generate_with_and_without_cache_identical(model):
    idx = torch.randint(0, CFG.vocab_size, (2, 5))
    a = model.generate(idx, 20, temperature=0.0, use_cache=True)
    b = model.generate(idx, 20, temperature=0.0, use_cache=False)
    assert a.shape == (2, 25)
    assert torch.equal(a, b)


def test_sampled_generation_identical_with_same_seed(model):
    idx = torch.randint(0, CFG.vocab_size, (1, 5))
    kw = dict(temperature=0.9, top_k=20, top_p=0.9)
    a = model.generate(idx, 15, use_cache=True, generator=torch.Generator().manual_seed(1), **kw)
    b = model.generate(idx, 15, use_cache=False, generator=torch.Generator().manual_seed(1), **kw)
    assert torch.equal(a, b)


def test_rejects_sequence_longer_than_block(model):
    with pytest.raises(ValueError):
        model(torch.zeros(1, CFG.block_size + 1, dtype=torch.long))


def test_top_k_and_top_p_filtering():
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0]])
    g = torch.Generator().manual_seed(0)
    picks = {sample_next(logits, 1.0, top_k=2, generator=g).item() for _ in range(200)}
    assert picks <= {0, 1}
    # softmax([4,3,2,1,0]) ~ [.64,.24,.09,...]: top_p=0.5 keeps only the argmax.
    picks = {sample_next(logits, 1.0, top_p=0.5, generator=g).item() for _ in range(200)}
    assert picks == {0}
    assert sample_next(logits, temperature=0.0).item() == 0


def test_lr_schedule_warmup_and_cosine():
    tc = TrainConfig(lr=1e-3, min_lr=1e-4, warmup_iters=10, max_iters=110)
    assert lr_at(0, tc) == pytest.approx(1e-4)
    assert lr_at(9, tc) == pytest.approx(1e-3)
    assert lr_at(60, tc) == pytest.approx((1e-3 + 1e-4) / 2)
    assert lr_at(110, tc) == pytest.approx(1e-4)


def test_overfits_a_single_batch():
    torch.manual_seed(0)
    m = GPT(CFG)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(0, CFG.vocab_size, (4, 16))
    y = torch.roll(x, -1, dims=1)
    for _ in range(150):
        _, loss, _ = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1
