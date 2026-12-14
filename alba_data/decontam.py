"""Benchmark decontamination: drop any training document that shares a word 13-gram with a benchmark problem.

The index holds the n-grams of HumanEval, MBPP (all splits) and MultiPL-E (HumanEval and MBPP translated to the
languages Alba trains on): prompts, reference solutions and tests. Translations of one problem count as one
problem, and two kinds of n-gram are left out of the index because they match ordinary code, not leaks:
  * boilerplate found in more than `max_problems` problems (`#include <bits/stdc++.h>`, test harness lines);
  * windows with fewer than MIN_INFORMATIVE distinct informative words (3+ characters, not a number), such as
    `2 3 5 7 11 13 ...` or `for i in range n for j in range 0 n i 1`, which a first run flagged in 7% of the
    OpenCodeInstruct exercises."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .hashing import WORD, text_ngrams


def _rows(repo: str, path_prefix: str):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    fs = HfFileSystem()
    files = sorted(s.rfilename for s in HfApi().dataset_info(repo).siblings
                   if s.rfilename.startswith(path_prefix) and s.rfilename.endswith(".parquet"))
    for f in files:
        with fs.open(f"datasets/{repo}/{f}", "rb") as fh:
            yield from pq.read_table(fh).to_pylist()


def load_benchmarks(cfg: dict) -> dict[str, list[str]]:
    """problem key ("HumanEval_0", "mbpp_2") -> texts. Network access to the Hugging Face Hub."""
    b, out = cfg["benchmarks"], defaultdict(list)
    for r in _rows(b["humaneval"], "openai_humaneval/"):
        out[r["task_id"].replace("/", "_")] += [r["prompt"], r["canonical_solution"], r["test"]]
    for r in _rows(b["mbpp"], "full/"):
        out[f"mbpp_{r['task_id']}"] += [r["text"], r["code"], *r["test_list"]]
    for lang in cfg["multipl_e_languages"]:
        for bench in ("humaneval", "mbpp"):
            for r in _rows(b["multipl_e"], f"{bench}-{lang}/"):
                key = "_".join(r["name"].split("_")[:2])              # HumanEval_0_has_close_elements -> HumanEval_0
                key = key if key.startswith("HumanEval") else key.lower()
                out[key] += [r["prompt"], r["tests"]]
    return dict(out)


MIN_INFORMATIVE = 5


def informative(words: list[str]) -> int:
    return len({w for w in words if len(w) >= 3 and not w.isdigit()})


def build_index(problems: dict[str, list[str]], n: int, max_problems: int) -> tuple[np.ndarray, dict]:
    owners: dict[int, set[str]] = defaultdict(set)
    generic = 0
    for key, texts in problems.items():
        for t in texts:
            words = WORD.findall(t.lower())
            for i, h in enumerate(text_ngrams(t, n).tolist()):
                if informative(words[i:i + n]) < MIN_INFORMATIVE:
                    generic += 1
                    continue
                owners[h].add(key)
    keep = np.array(sorted(h for h, ks in owners.items() if len(ks) <= max_problems), dtype=np.uint64)
    stats = {"problems": len(problems), "ngrams": len(owners), "ngrams_kept": int(len(keep)),
             "windows_skipped_as_generic": generic, "min_informative_words": MIN_INFORMATIVE,
             "ngrams_dropped_as_boilerplate": len(owners) - int(len(keep))}
    return keep, stats


def is_contaminated(text: str, index: np.ndarray, n: int) -> bool:
    if len(index) == 0:
        return False
    h = text_ngrams(text, n)
    if len(h) == 0:
        return False
    pos = np.searchsorted(index, h)
    pos[pos == len(index)] = 0
    return bool((index[pos] == h).any())


def save_index(path: Path, index: np.ndarray, stats: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, index)
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def load_index(path: Path) -> np.ndarray:
    return np.load(path)
