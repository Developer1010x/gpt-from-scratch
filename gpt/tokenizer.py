"""Byte-level BPE tokenizer.

Every string is first turned into UTF-8 bytes, so the base vocabulary is the
256 possible byte values and *any* text round-trips losslessly. Training then
repeatedly finds the most frequent adjacent pair of token ids and replaces it
with a new id ("a merge") until the vocabulary reaches the requested size.

Text is pre-split with a regex (words, numbers, punctuation, whitespace) so
merges never cross those boundaries, e.g. "dog." never becomes one token.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# Simplified GPT-2 style pre-tokenizer (stdlib `re` has no \p{L}, so ASCII
# letter classes are used; non-ASCII characters still work, they are just
# grouped with punctuation).
SPLIT_PATTERN = r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: dict[tuple[int, int], int] | None = None):
        # merges: (left_id, right_id) -> new_id, in the order they were learned.
        self.merges: dict[tuple[int, int], int] = dict(merges or {})
        self.pattern = re.compile(SPLIT_PATTERN)
        self._build_vocab()
        self._cache: dict[str, list[int]] = {}

    def _build_vocab(self) -> None:
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in self.merges.items():
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    # ------------------------------------------------------------------ train
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> BPETokenizer:
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (the byte alphabet)")
        # Count each distinct pre-token once; BPE statistics are weighted by frequency.
        chunk_counts = Counter(self.pattern.findall(text))
        words = [list(c.encode("utf-8")) for c in chunk_counts]
        freqs = list(chunk_counts.values())

        self.merges = {}
        for step in range(vocab_size - 256):
            stats: Counter[tuple[int, int]] = Counter()
            for w, f in zip(words, freqs, strict=True):
                for pair in zip(w, w[1:], strict=False):
                    stats[pair] += f
            if not stats:
                break  # nothing left to merge
            pair = max(stats, key=stats.__getitem__)
            new_id = 256 + step
            self.merges[pair] = new_id
            words = [_merge(w, pair, new_id) if len(w) > 1 else w for w in words]
            if verbose and step % 100 == 0:
                print(f"merge {step}: {pair} -> {new_id} (count {stats[pair]})")
        self._build_vocab()
        self._cache.clear()
        return self

    # ------------------------------------------------------- encode / decode
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the earliest-learned merge available, exactly as in training.
            pairs = set(zip(ids, ids[1:], strict=False))
            pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in self.pattern.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        # A sampled sequence can end mid-character; replace rather than crash.
        return data.decode("utf-8", errors="replace")

    # ---------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        payload = {
            "type": "byte-bpe",
            "pattern": SPLIT_PATTERN,
            "merges": [[a, b] for (a, b) in self.merges],
        }
        Path(path).write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        payload = json.loads(Path(path).read_text())
        merges = {(a, b): 256 + i for i, (a, b) in enumerate(payload["merges"])}
        return cls(merges)
