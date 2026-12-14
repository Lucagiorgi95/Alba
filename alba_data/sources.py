"""Streaming readers for the Hub datasets of configs/data.yaml and the per-file cleaning worker.

Files are read straight from the Hub (HfFileSystem) and reading stops as soon as the file's character quota is
met, so only the part of each dataset that is used is downloaded."""
from __future__ import annotations

import gzip
import json
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import filters
from .decontam import is_contaminated

BLOCK = 8 << 20


@dataclass
class Task:
    group: str            # e.g. "code-python", "opencodeinstruct", "fineweb-edu", "fineweb2-ita"
    kind: str             # stack | opencodeinstruct | fineweb_edu | fineweb2_ita
    repo: str
    file: str
    cap_chars: int        # stop once this many characters of kept text are written
    out: str              # jsonl.gz written by the worker
    language: str = ""    # stack: keep only records of this language
    row_groups: tuple[int, int] | None = None   # parquet: read only row groups [start, stop)
    options: dict = field(default_factory=dict)
    skip: int = 0         # records already read by an earlier pass (top-up of a file cut at its quota)


def hf_open(repo: str, file: str):
    from huggingface_hub import HfFileSystem

    return HfFileSystem().open(f"datasets/{repo}/{file}", "rb", block_size=BLOCK)


def list_files(repo: str, prefix: str = "", suffix: str = "") -> list[str]:
    from huggingface_hub import HfApi

    return sorted(s.rfilename for s in HfApi().dataset_info(repo).siblings
                  if s.rfilename.startswith(prefix) and s.rfilename.endswith(suffix))


def stack_shard_languages(repo: str, cache: Path) -> dict[str, str]:
    """file -> language of its first record (the shards are written language by language)."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from concurrent.futures import ThreadPoolExecutor

    files = list_files(repo, suffix=".json.gz")

    def first(f):
        with hf_open(repo, f) as fh:
            return json.loads(gzip.open(fh, "rt", encoding="utf-8").readline())["metadata"]["language"]

    with ThreadPoolExecutor(16) as ex:
        out = dict(zip(files, ex.map(first, files)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Record readers: yield (id, text, licence, source, metadata-for-filters)
# ---------------------------------------------------------------------------------------------------------------
def _parquet_rows(fh, columns: list[str], row_groups: tuple[int, int] | None = None) -> Iterator[dict]:
    import pyarrow.parquet as pq

    rg = list(range(*row_groups)) if row_groups else None
    for batch in pq.ParquetFile(fh).iter_batches(batch_size=1024, columns=columns, row_groups=rg):
        yield from batch.to_pylist()


def parquet_row_groups(repo: str, files: list[str]) -> dict[str, int]:
    """file -> number of row groups (footers only)."""
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor

    def n(f):
        with hf_open(repo, f) as fh:
            return pq.ParquetFile(fh).metadata.num_row_groups

    with ThreadPoolExecutor(16) as ex:
        return dict(zip(files, ex.map(n, files)))


def read_stack(t: Task, fh) -> Iterator[tuple]:
    for line in gzip.open(fh, "rt", encoding="utf-8"):
        r = json.loads(line)
        m = r["metadata"]
        if m.get("language") != t.language:
            yield None                                       # counted as "other_language"
            continue
        yield r["id"], r["text"], m.get("license", ""), f"{m.get('repo_name', '')}{m.get('path', '')}", m


def format_opencodeinstruct(r: dict) -> str:
    """Problem statement, the generated solution (already a markdown code block) and its passing tests."""
    tests = json.loads(r["unit_tests"]) if r.get("unit_tests") else []
    text = f"{r['input'].strip()}\n\n{r['output'].strip()}\n"
    if tests:
        text += "\nTests:\n```python\n" + "\n".join(x.strip() for x in tests) + "\n```\n"
    return text


def read_opencodeinstruct(t: Task, fh) -> Iterator[tuple]:
    cols = ["id", "input", "output", "unit_tests", "average_test_score"]
    for r in _parquet_rows(fh, cols, t.row_groups):
        if float(r["average_test_score"] or 0) < t.options.get("min_test_score", 1.0):
            yield "failed_tests"
            continue
        yield r["id"], format_opencodeinstruct(r), "CC-BY-4.0", "nvidia/OpenCodeInstruct", None


def read_fineweb(t: Task, fh) -> Iterator[tuple]:
    cols = ["id", "text", "url"] + (["int_score"] if t.kind == "fineweb_edu" else [])
    for r in _parquet_rows(fh, cols, t.row_groups):
        if t.kind == "fineweb_edu" and (r["int_score"] or 0) < t.options.get("min_int_score", 3):
            yield "low_edu_score"
            continue
        yield r["id"], r["text"], "ODC-By-1.0", r["url"], None


READERS = {"stack": read_stack, "opencodeinstruct": read_opencodeinstruct, "fineweb_edu": read_fineweb,
           "fineweb2_ita": read_fineweb}


def reason_for(kind: str, text: str, meta) -> str | None:
    if kind == "stack":
        return filters.code_reason(text, meta)
    if kind == "fineweb2_ita":
        return filters.italian_tech_reason(text)
    if kind == "fineweb_edu":
        return filters.text_reason(text)
    return None


# ---------------------------------------------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------------------------------------------
_INDEX: np.ndarray | None = None
_NGRAM = 13


def init_worker(index_path: str, ngram: int) -> None:
    global _INDEX, _NGRAM
    _INDEX, _NGRAM = (np.load(index_path) if index_path else np.empty(0, np.uint64)), ngram


def clean_file(t: Task, retries: int = 6) -> dict:
    """Filter + decontaminate one file into t.out. Returns counters; re-reads the file from the start on any
    error (the partial output is overwritten). The Hub's timeouts surface as several exception types (OSError,
    EOFError, httpx.ReadTimeout, ...), so every exception is retried, with a growing pause."""
    for attempt in range(retries):
        try:
            return _clean_file(t)
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(min(300, 15 * 2 ** attempt))
            print(f"retry {attempt + 1}/{retries - 1} {t.file} {t.row_groups or ''}: {e!r}", flush=True)
    raise AssertionError


def _clean_file(t: Task) -> dict:
    stats, kept_chars = Counter(), 0
    Path(t.out).parent.mkdir(parents=True, exist_ok=True)
    with hf_open(t.repo, t.file) as fh, gzip.open(t.out, "wt", encoding="utf-8", compresslevel=3) as out:
        for n, item in enumerate(READERS[t.kind](t, fh)):
            if n < t.skip:
                continue
            stats["read"] += 1
            if item is None:
                stats["other_language"] += 1
                continue
            if isinstance(item, str):
                stats[item] += 1
                continue
            doc_id, text, licence, src, meta = item
            reason = reason_for(t.kind, text, meta)
            if reason is None and is_contaminated(text, _INDEX, _NGRAM):
                reason = "benchmark_overlap"
            if reason:
                stats[reason] += 1
                continue
            out.write(json.dumps({"id": doc_id, "text": text, "licence": licence, "src": src},
                                 ensure_ascii=False) + "\n")
            stats["kept"] += 1
            kept_chars += len(text)
            if kept_chars >= t.cap_chars:
                stats["stopped_at_quota"] = 1
                break
    stats["kept_chars"] = kept_chars
    return {"group": t.group, "file": t.file, "row_groups": list(t.row_groups or ()), "skip": t.skip,
            "part": Path(t.out).name,
            "cap_chars": t.cap_chars, **stats}
