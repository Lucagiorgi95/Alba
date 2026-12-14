"""python -m alba_data <stage> [--config configs/data.yaml] [--groups a,b] [--total-tokens N] [--workers N]

Stages: decontam-index, clean, dedup, tokenizer, tokenize, report, all (= every stage in this order).
--root puts data/, tokenizer/ and reports/ under another directory (smoke tests); --no-decontam skips the
benchmark filter (tests only: the G2 report must come from a decontaminated run)."""
from __future__ import annotations

import os

# One BLAS/OpenMP thread per process, set before numpy loads: the stages run one process per core, and 60 workers
# x 64 OpenBLAS threads exhausted the thread limit of the rented container (pool hung on 2026-12-14).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import multiprocessing as mp

from . import pipeline as P  # noqa: E402

STAGES = ["decontam-index", "clean", "dedup", "tokenizer", "tokenize", "report"]


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m alba_data")
    ap.add_argument("stage", choices=STAGES + ["all"])
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--groups", help="comma-separated group names (default: all)")
    ap.add_argument("--total-tokens", type=float)
    ap.add_argument("--val-tokens", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--root", help="base directory for the config's relative paths")
    ap.add_argument("--no-decontam", action="store_true")
    a = ap.parse_args()
    cfg = P.load(a.config, total_tokens=int(a.total_tokens) if a.total_tokens else None,
                 val_tokens_per_group=a.val_tokens, workers=a.workers, root=a.root)
    gs = P.select(cfg, a.groups)
    stages = STAGES if a.stage == "all" else [a.stage]
    if a.no_decontam and "decontam-index" in stages:
        stages.remove("decontam-index")
    for s in stages:
        P.log(f"== {s} ({len(gs)} groups, {cfg['total_tokens'] / 1e9:.3g}B tokens, {cfg['workers']} workers)")
        if s == "decontam-index":
            P.stage_decontam_index(cfg)
        elif s == "clean":
            P.stage_clean(cfg, gs, decontaminate=not a.no_decontam)
        elif s == "dedup":
            P.stage_dedup(cfg, gs)
        elif s == "tokenizer":
            P.stage_tokenizer(cfg, P.groups(cfg) if not a.groups else gs)
        elif s == "tokenize":
            P.stage_tokenize(cfg, gs)
        elif s == "report":
            P.stage_report(cfg, gs)


if __name__ == "__main__":
    mp.freeze_support()
    main()
