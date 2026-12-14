"""Token shards: one flat uint16 stream per group (`<name>.bin`) with an int64 index of document starts
(`<name>.idx.npy`, length docs + 1). Every document already ends with the EOS token (id 0), so a training loader can
concatenate windows freely and rebuild document boundaries (cu_seqlens / seq_idx) from the index or from EOS."""
from __future__ import annotations

from pathlib import Path

import numpy as np

DTYPE = np.uint16


class ShardWriter:
    def __init__(self, prefix: Path):
        prefix.parent.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.f = open(f"{prefix}.bin", "wb")
        self.starts = [0]

    def add(self, ids) -> None:
        a = np.asarray(ids, dtype=DTYPE)
        self.f.write(a.tobytes())
        self.starts.append(self.starts[-1] + len(a))

    @property
    def tokens(self) -> int:
        return self.starts[-1]

    @property
    def docs(self) -> int:
        return len(self.starts) - 1

    def close(self) -> None:
        self.f.close()
        np.save(f"{self.prefix}.idx.npy", np.asarray(self.starts, dtype=np.int64))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Shard:
    def __init__(self, prefix: Path):
        self.tokens = np.memmap(f"{prefix}.bin", dtype=DTYPE, mode="r")
        self.starts = np.load(f"{prefix}.idx.npy")
        assert self.starts[-1] == len(self.tokens), f"{prefix}: index and token stream disagree"

    def __len__(self) -> int:
        return len(self.starts) - 1

    def doc(self, i: int) -> np.ndarray:
        return np.asarray(self.tokens[self.starts[i]: self.starts[i + 1]])
