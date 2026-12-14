"""A randomly initialised Alba checkpoint (Gate G1: the export chain is tested before any training).

    python scripts/make_random_checkpoint.py --eos-token-id 0 --seed 0 --out checkpoints/random-g1.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from alba.checkpoint import save_model  # noqa: E402
from alba.config import DEFAULT_CONFIG, load_config  # noqa: E402
from alba.modeling import AlbaForCausalLM, param_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--eos-token-id", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="config overrides (YAML values), e.g. hidden_size=64 indexer_budget=64 for test models")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    over = {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in args.set)}
    over = {k: tuple(v) if isinstance(v, list) else v for k, v in over.items()}
    cfg = load_config(args.config, eos_token_id=args.eos_token_id, **over)
    model = AlbaForCausalLM(cfg)
    rep = param_report(model)
    save_model(model, args.out, {"seed": args.seed, "kind": "random-init"})
    print(f"saved {args.out}: inference {rep['inference_total'] / 1e6:.3f}M, mtp {rep['mtp'] / 1e6:.3f}M")


if __name__ == "__main__":
    main()
