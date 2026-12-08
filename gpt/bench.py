"""Benchmark decoding speed with and without the KV cache.

    python -m gpt.bench --device mps --new-tokens 240 --repeats 3

Uses greedy decoding (temperature 0) so both modes must produce identical tokens;
the script checks that before reporting numbers.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch

from gpt.sample import load_model
from gpt.tokenizer import BPETokenizer
from gpt.train import pick_device


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def time_generate(model, idx, n, use_cache, device) -> tuple[float, torch.Tensor]:
    sync(device)
    t0 = time.perf_counter()
    out = model.generate(idx, n, temperature=0.0, use_cache=use_cache)
    sync(device)
    return time.perf_counter() - t0, out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt", type=Path, default=Path("out/ckpt.pt"))
    p.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    p.add_argument("--prompt", default="It is a truth universally acknowledged")
    p.add_argument(
        "--new-tokens",
        type=int,
        default=None,
        help="default: fill the context window (block_size - prompt length)",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    device = pick_device(a.device)
    torch.manual_seed(0)
    tok = BPETokenizer.load(a.tokenizer)
    model = load_model(a.ckpt, device)
    idx = torch.tensor([tok.encode(a.prompt)], device=device)
    n = a.new_tokens or model.cfg.block_size - idx.shape[1]

    model.generate(idx, 8, temperature=0.0, use_cache=True)  # warm-up (kernel compilation)
    model.generate(idx, 8, temperature=0.0, use_cache=False)

    results = {}
    for use_cache in (False, True):
        times, out = [], None
        for _ in range(a.repeats):
            dt, out = time_generate(model, idx, n, use_cache, device)
            times.append(dt)
        results[use_cache] = (statistics.median(times), out)

    same = torch.equal(results[False][1], results[True][1])
    print(
        f"device={device} params={model.num_params():,} prompt_tokens={idx.shape[1]} "
        f"new_tokens={n} repeats={a.repeats} (median)"
    )
    for use_cache in (False, True):
        dt = results[use_cache][0]
        label = "with KV cache   " if use_cache else "without KV cache"
        print(f"  {label}: {n / dt:8.1f} tokens/s  ({dt:.3f}s)")
    print(
        f"  speedup: {results[False][0] / results[True][0]:.2f}x | greedy outputs identical: {same}"
    )
    if not same:
        raise SystemExit("cached and uncached generation disagree")


if __name__ == "__main__":
    main()
