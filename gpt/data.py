"""Clean a downloaded public-domain book, train the tokenizer, write token id files.

    make data   # curl downloads data/raw.txt, then: python -m gpt.data
                # -> data/book.txt, data/tokenizer.json, data/{train,val}.bin

The download is done with curl in the Makefile (it uses the OS trust store, which
behaves better behind TLS-intercepting proxies than Python's bundled certs).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from gpt.tokenizer import BPETokenizer


def strip_gutenberg(text: str) -> str:
    """Drop the Project Gutenberg licence header/footer, keep the book itself."""
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start != -1:
        text = text[text.find("\n", start) + 1 :]
        end = text.find("*** END OF")
    if end != -1:
        text = text[:end]
    return text.replace("\r\n", "\n").strip() + "\n"


def prepare(raw: Path, out_dir: Path, vocab_size: int, val_frac: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    text = strip_gutenberg(raw.read_text(encoding="utf-8-sig"))
    (out_dir / "book.txt").write_text(text)
    print(f"book: {len(text):,} characters")

    t0 = time.perf_counter()
    tok = BPETokenizer().train(text, vocab_size)
    tok.save(out_dir / "tokenizer.json")
    print(f"tokenizer: vocab {tok.vocab_size} trained in {time.perf_counter() - t0:.1f}s")

    ids = np.array(tok.encode(text), dtype=np.uint16)
    assert tok.decode(ids.tolist()) == text, "tokenizer round-trip failed"
    n_val = int(len(ids) * val_frac)
    ids[:-n_val].tofile(out_dir / "train.bin")
    ids[-n_val:].tofile(out_dir / "val.bin")
    print(
        f"tokens: {len(ids):,} ({len(text.encode()) / len(ids):.2f} bytes/token), "
        f"train {len(ids) - n_val:,} / val {n_val:,}"
    )


def load_tokens(path: Path) -> torch.Tensor:
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16).astype(np.int64))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    p.add_argument("--raw", type=Path, default=Path("data/raw.txt"))
    p.add_argument("--vocab-size", type=int, default=1024)
    p.add_argument("--val-frac", type=float, default=0.1)
    a = p.parse_args()
    prepare(a.raw, a.out_dir, a.vocab_size, a.val_frac)


if __name__ == "__main__":
    main()
