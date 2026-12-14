"""Deterministic word n-gram hashing (decontamination) and MinHash signatures (near-duplicate removal).

Words are \\w+ runs, lowercased, hashed with CRC-32 (stable across processes, unlike Python's str hash). An n-gram
hash is a polynomial over the word hashes modulo 2^64, computed with numpy for all windows at once."""
from __future__ import annotations

import re
import zlib

import numpy as np

WORD = re.compile(r"\w+")
_P = np.uint64(0x100000001B3)          # FNV-64 prime as the polynomial base


def word_ids(text: str) -> np.ndarray:
    return np.fromiter((zlib.crc32(w.encode()) for w in WORD.findall(text.lower())), dtype=np.uint64)


def ngram_hashes(ids: np.ndarray, n: int) -> np.ndarray:
    """uint64 hash of every window of n consecutive word ids (empty if the text is shorter than n words)."""
    m = len(ids) - n + 1
    if m <= 0:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = h * _P + ids[j: j + m] + np.uint64(1)
    return h


def text_ngrams(text: str, n: int) -> np.ndarray:
    return ngram_hashes(word_ids(text), n)


class MinHasher:
    def __init__(self, num_perm: int = 128, shingle: int = 5, max_shingles: int = 20000, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, 2**63, num_perm, dtype=np.uint64) | np.uint64(1)    # odd multipliers
        self.b = rng.integers(0, 2**63, num_perm, dtype=np.uint64)
        self.shingle, self.max_shingles, self.num_perm = shingle, max_shingles, num_perm

    def signature(self, text: str) -> np.ndarray:
        """uint32[num_perm] MinHash of the word shingles (multiply-shift hashing); all-max if the text is tiny."""
        x = np.unique(text_ngrams(text, self.shingle))[: self.max_shingles]
        if len(x) == 0:
            return np.full(self.num_perm, np.iinfo(np.uint32).max, dtype=np.uint32)
        with np.errstate(over="ignore"):
            h = (self.a[:, None] * x[None, :] + self.b[:, None]) >> np.uint64(32)
        return h.min(axis=1).astype(np.uint32)

