"""Training-step throughput of the optimised model (alba/modeling.py): tokens/s, MFU estimate, peak memory.

    python scripts/bench_train.py --seq 4096 --batch 1 --dtype fp16 --checkpointing --steps 5

Synthetic token ids (throughput does not depend on the data); AdamW on every parameter (the Muon split of
Phase 4 costs about the same per step). One JSON line per run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from alba.config import load_config, load_yaml_section  # noqa: E402
from alba.modeling import GDN_BACKENDS, AlbaForCausalLM, fla_available, param_report  # noqa: E402

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def active_params(model: AlbaForCausalLM) -> int:
    """Parameters touched per token per loop pass (top-k of the routed experts), with the loop counted R times."""
    c = model.config
    rep = param_report(model)["buckets"]
    routed = rep.get("moe_routed_experts", 0)
    per_layer_dense = sum(v for k, v in rep.items() if k not in ("mtp", "embedding (tied)", "ple_table",
                                                                   "moe_routed_experts"))
    core = per_layer_dense + routed * c.num_experts_per_tok / c.num_experts
    return int(core * c.num_loops + rep.get("embedding (tied)", 0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--attn-mode", choices=["dense", "sparse"], default="dense")
    ap.add_argument("--gdn-backend", choices=GDN_BACKENDS, default="auto",
                    help="auto = flash-linear-attention on a GPU when installed, else PyTorch")
    ap.add_argument("--compile", action="store_true", help="torch.compile each decoder layer (needs Triton)")
    ap.add_argument("--peak-tflops", type=float, default=18.3,
                    help="measured fp16 GEMM TFLOP/s of the device (G0) for the MFU estimate")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = load_config(eos_token_id=0)
    model = AlbaForCausalLM(cfg).to(args.device).train()
    model.model.gradient_checkpointing = args.checkpointing
    model.set_gdn_backend(args.gdn_backend)
    gdn = "fla" if args.gdn_backend == "fla" or (args.gdn_backend == "auto" and fla_available()
                                                  and args.device.startswith("cuda")) else "torch"
    if args.compile:
        torch._dynamo.config.cache_size_limit = 64      # see alba/train.py
        torch._dynamo.config.accumulated_cache_size_limit = 512
        for layer in list(model.model.layers) + ([model.mtp.layer] if model.mtp is not None else []):
            layer.compile()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=args.device.startswith("cuda"))
    dt = DTYPES[args.dtype]
    clip = load_yaml_section("training")["grad_clip"]
    use_amp = dt != torch.float32
    scaler = torch.amp.GradScaler(enabled=dt == torch.float16)
    ids = torch.randint(1, cfg.vocab_size, (args.batch, args.seq), device=args.device)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for step in range(args.warmup + args.steps):
        sync(args.device)
        t0 = time.time()
        with torch.autocast(args.device.split(":")[0], dtype=dt, enabled=use_amp):
            out = model(ids, labels=ids, attn_mode=args.attn_mode, use_mtp=not args.no_mtp)
        scaler.scale(out["loss"]).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sync(args.device)
        if step >= args.warmup:
            times.append(time.time() - t0)
        losses.append(float(out["loss"].detach()))
    s = sum(times) / len(times)
    tok = args.batch * args.seq
    act = active_params(model)
    flops_per_tok = 6 * act                                  # dense-equivalent estimate, attention excluded
    res = {"device": torch.cuda.get_device_name() if args.device.startswith("cuda") else "cpu",
           "torch": torch.__version__, "dtype": args.dtype, "seq": args.seq, "batch": args.batch,
           "loops": cfg.num_loops, "checkpointing": args.checkpointing, "mtp": not args.no_mtp,
           "attn_mode": args.attn_mode, "gdn_backend": gdn, "compile": args.compile, "steps": args.steps, "seed": args.seed, "s_per_step": round(s, 3),
           "tok_per_s": round(tok / s, 1), "active_params_per_token_with_loop": act,
           "mfu_estimate": round(flops_per_tok * tok / s / (args.peak_tflops * 1e12), 4),
           "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if args.device.startswith("cuda")
           else None, "losses": [round(x, 3) for x in losses], "grad_clip": clip}
    print(json.dumps(res))


if __name__ == "__main__":
    main()
