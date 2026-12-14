"""Export mode A: unroll the loop into num_loops * U independent layers and write an official
`Qwen4MoeForCausalLM` checkpoint (text only, MTP excluded) with transformers' own `save_pretrained`, so the
on-disk layout (sharded PLE table, expert tensors) is exactly what llama.cpp's converter expects.

    python -m alba.export_hf --checkpoint checkpoints/alba.pt --tokenizer tokenizer/alba --out outputs/hf/alba
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import torch

from .checkpoint import load_model
from .config import ROOT
from .modeling import AlbaForCausalLM, unrolled_state_dict

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
                   "generation_config.json")


def _ple_rows(model: AlbaForCausalLM) -> int:
    for name, p in model.named_parameters():
        if name.endswith("ngram_embedding.weight") and not name.startswith("mtp."):
            return p.shape[0]
    return 0


def build_hf_model(model: AlbaForCausalLM, dtype: torch.dtype = torch.float32,
                   attn_implementation: str = "eager"):
    """The official transformers model holding the unrolled weights of `model`."""
    import transformers

    cfg = model.config
    rows = _ple_rows(model)
    if rows and rows % cfg.split_ngram_parts:
        raise ValueError(f"split_ngram_parts={cfg.split_ngram_parts} must divide the {rows} PLE rows")
    hf_cfg = transformers.Qwen4MoeTextConfig(**cfg.hf_text_config_dict())
    hf_cfg.architectures = ["Qwen4MoeForCausalLM"]
    hf_cfg._attn_implementation = attn_implementation
    hf_cfg.torch_dtype = dtype
    with torch.device("meta"):
        hf = transformers.Qwen4MoeForCausalLM(hf_cfg)
    sd = unrolled_state_dict(model)
    hf.load_state_dict(sd, strict=True, assign=True)
    hf.tie_weights()
    # non-persistent buffers (RoPE inv_freq) are not in the state dict: rebuild the rotary module for real
    hf.model.rotary_emb = type(hf.model.rotary_emb)(hf_cfg)
    hf = hf.to(dtype=dtype)
    for n, b in hf.named_buffers():
        if b.is_meta:
            raise RuntimeError(f"buffer {n} still on meta device")
    if hf.lm_head.weight.data_ptr() != hf.model.embed_tokens.weight.data_ptr() and cfg.tie_word_embeddings:
        raise RuntimeError("lm_head is not tied to embed_tokens")
    return hf.eval()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def export_hf(model: AlbaForCausalLM, out_dir: str | os.PathLike, tokenizer_dir: str | os.PathLike | None = None,
              dtype: torch.dtype = torch.float32, source: str = "") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hf = build_hf_model(model.cpu().float(), dtype)
    hf.save_pretrained(out, safe_serialization=True)
    if tokenizer_dir is not None:
        for f in TOKENIZER_FILES:
            if (Path(tokenizer_dir) / f).is_file():
                shutil.copy2(Path(tokenizer_dir) / f, out / f)
    c = model.config
    meta = {"source": str(source), "commit": _git_commit(), "num_loops": c.num_loops,
            "num_unique_layers": c.num_unique_layers, "unrolled_layers": c.num_logical_layers,
            "ple_layer_ids_1based": list(c.ple_layer_ids), "dtype": str(dtype).replace("torch.", "")}
    (out / "alba_export.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    args = ap.parse_args()
    model, _ = load_model(args.checkpoint)
    path = export_hf(model, args.out, args.tokenizer, getattr(torch, args.dtype), source=args.checkpoint)
    print(f"exported {path}")


if __name__ == "__main__":
    main()
