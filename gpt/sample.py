"""Generate text from a trained checkpoint.

python -m gpt.sample --prompt "It is a truth" --max-new-tokens 200 --temperature 0.8 --top-p 0.9
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gpt.model import GPT, GPTConfig
from gpt.tokenizer import BPETokenizer
from gpt.train import pick_device


def load_model(ckpt_path: Path, device: torch.device) -> GPT:
    # weights_only=True: the checkpoint holds only tensors and plain dicts, so refuse
    # to unpickle arbitrary objects.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt", type=Path, default=Path("out/ckpt.pt"))
    p.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    p.add_argument("--prompt", default="It is a truth universally acknowledged")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    device = pick_device(a.device)
    tok = BPETokenizer.load(a.tokenizer)
    model = load_model(a.ckpt, device)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    idx = torch.tensor([tok.encode(a.prompt)], device=device)
    out = model.generate(
        idx,
        a.max_new_tokens,
        temperature=a.temperature,
        top_k=a.top_k,
        top_p=a.top_p,
        use_cache=not a.no_cache,
        generator=gen,
    )
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
