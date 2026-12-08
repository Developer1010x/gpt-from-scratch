"""Train the GPT on the prepared token files.

    python -m gpt.train --max-iters 1200 --batch-size 32
Every field of TrainConfig / GPTConfig is a CLI flag (underscores -> dashes).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from gpt.data import load_tokens
from gpt.model import GPT, GPTConfig
from gpt.tokenizer import BPETokenizer


@dataclass
class TrainConfig:
    data_dir: str = "data"
    out_dir: str = "out"
    batch_size: int = 32
    max_iters: int = 1200
    eval_interval: int = 200
    eval_iters: int = 20
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def lr_at(it: int, tc: TrainConfig) -> float:
    """Linear warmup to tc.lr, then cosine decay to tc.min_lr at tc.max_iters."""
    if it < tc.warmup_iters:
        return tc.lr * (it + 1) / tc.warmup_iters
    progress = min(1.0, (it - tc.warmup_iters) / max(1, tc.max_iters - tc.warmup_iters))
    return tc.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (tc.lr - tc.min_lr)


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: torch.device):
    """Random contiguous windows; targets are the inputs shifted by one token."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, mc: GPTConfig, tc: TrainConfig, device) -> dict[str, float]:
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [
            model(*get_batch(data, mc.block_size, tc.batch_size, device))[1].item()
            for _ in range(tc.eval_iters)
        ]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def configure_optimizer(model: GPT, tc: TrainConfig) -> torch.optim.AdamW:
    # Decay only matrices (linear weights, embeddings); not biases or LayerNorm gains.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": tc.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=tc.lr, betas=(0.9, 0.95))


def train(mc: GPTConfig, tc: TrainConfig) -> None:
    torch.manual_seed(tc.seed)
    device = pick_device(tc.device)
    data_dir, out_dir = Path(tc.data_dir), Path(tc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = BPETokenizer.load(data_dir / "tokenizer.json")
    mc.vocab_size = tok.vocab_size
    splits = {
        "train": load_tokens(data_dir / "train.bin"),
        "val": load_tokens(data_dir / "val.bin"),
    }

    model = GPT(mc).to(device)
    opt = configure_optimizer(model, tc)
    print(
        f"device={device} params={model.num_params():,} "
        f"train_tokens={len(splits['train']):,} val_tokens={len(splits['val']):,}"
    )

    log, best_val = [], float("inf")
    t0 = time.perf_counter()
    for it in range(tc.max_iters + 1):
        if it % tc.eval_interval == 0 or it == tc.max_iters:
            losses = estimate_loss(model, splits, mc, tc, device)
            elapsed = time.perf_counter() - t0
            log.append(
                {
                    "iter": it,
                    "train_loss": round(losses["train"], 4),
                    "val_loss": round(losses["val"], 4),
                    "elapsed_s": round(elapsed, 1),
                }
            )
            print(
                f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                f"| lr {lr_at(it, tc):.2e} | {elapsed:.0f}s"
            )
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "model_config": asdict(mc),
                        "train_config": asdict(tc),
                        "iter": it,
                        "val_loss": best_val,
                    },
                    out_dir / "ckpt.pt",
                )
            (out_dir / "log.json").write_text(json.dumps(log, indent=1))
        if it == tc.max_iters:
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(it, tc)
        x, y = get_batch(splits["train"], mc.block_size, tc.batch_size, device)
        _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()

    print(
        f"done in {time.perf_counter() - t0:.0f}s, best val {best_val:.4f}, "
        f"checkpoint {out_dir / 'ckpt.pt'}"
    )


def parse_args() -> tuple[GPTConfig, TrainConfig]:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for cls in (GPTConfig, TrainConfig):
        for f in dataclasses.fields(cls):
            if f.name == "vocab_size":
                continue  # taken from the tokenizer
            p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    a = vars(p.parse_args())
    mc = GPTConfig(**{f.name: a[f.name] for f in dataclasses.fields(GPTConfig) if f.name in a})
    tc = TrainConfig(**{f.name: a[f.name] for f in dataclasses.fields(TrainConfig)})
    return mc, tc


if __name__ == "__main__":
    train(*parse_args())
