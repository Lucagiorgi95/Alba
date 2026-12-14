"""Gate G0: environment report and measured throughput of the reference model (reference/alba_ref.py).

The reference uses slow pure-PyTorch kernels (chunked delta rule in Python, dense-mask QSA, looped MoE),
so these numbers are a lower bound for the training code of Phase 1, not its expected speed.

    python scripts/bench_env.py --env-only
    python scripts/bench_env.py --device cuda --dtype fp16 --seq 1024 --batch 1 --steps 5
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))

from alba_ref import AlbaForCausalLM, load_config, param_report  # noqa: E402

DTYPES = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def env_report() -> dict:
    """Software versions and accelerator properties visible to PyTorch."""
    rep: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": getattr(torch.version, "hip", None),
        "cpu_threads": torch.get_num_threads(),
        "accelerator": None,
    }
    try:
        import psutil

        rep["ram_GiB"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        rep["accelerator"] = {
            "name": p.name,
            "arch": getattr(p, "gcnArchName", None),
            "memory_GiB": round(p.total_memory / 2**30, 2),
            "compute_units": p.multi_processor_count,
        }
    return rep


def matmul_tflops(device: str, dtype: torch.dtype, n: int = 4096, iters: int = 20) -> float:
    """Measured dense GEMM throughput, used as the practical peak for MFU."""
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    for _ in range(3):
        a @ b
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    sync(device)
    return 2 * n**3 * iters / (time.perf_counter() - t0) / 1e12


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def bench_train(args: argparse.Namespace) -> dict:
    """Time full training steps (forward + backward + AdamW) of the 150M reference config."""
    torch.manual_seed(args.seed)
    torch.set_default_device(args.device)       # the reference allocates on the default device
    cfg = load_config(ROOT / "configs" / "alba-150m.yaml", num_loops=args.loops)
    model = AlbaForCausalLM(cfg)
    rep = param_report(model)
    amp_dtype = DTYPES[args.dtype]
    use_amp = amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16 and args.device.startswith("cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=False)
    ids = torch.randint(1, cfg.vocab_size, (args.batch, args.seq))
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for step in range(args.warmup + args.steps):
        sync(args.device)
        t0 = time.perf_counter()
        with torch.autocast(device_type=args.device.split(":")[0], dtype=amp_dtype or torch.float32, enabled=use_amp):
            out = model(ids, labels=ids)
        scaler.scale(out["loss"]).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sync(args.device)
        if step >= args.warmup:
            times.append(time.perf_counter() - t0)
            losses.append(float(out["lm_loss"].detach()))
    tokens = args.batch * args.seq
    best = min(times)
    res = {
        "device": args.device, "dtype": args.dtype, "batch": args.batch, "seq": args.seq, "loops": args.loops,
        "seed": args.seed, "steps_timed": args.steps,
        "step_seconds_min": round(best, 3),
        "step_seconds_mean": round(sum(times) / len(times), 3),
        "tokens_per_s": round(tokens / best, 1),
        "lm_loss_first_timed": round(losses[0], 3),
        "loss_finite": all(l == l and abs(l) != float("inf") for l in losses),
        "active_compute_params_M": round(rep["active_compute_per_token"] / 1e6, 2),
    }
    # Estimate (not a measurement): 6 * active compute params per token, attention term ignored.
    flops_tok = 6 * rep["active_compute_per_token"]
    res["model_tflops_per_s_estimate"] = round(flops_tok * tokens / best / 1e12, 3)
    if args.device.startswith("cuda"):
        res["peak_mem_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        peak = matmul_tflops(args.device, amp_dtype or torch.float32)
        res["matmul_peak_tflops_measured"] = round(peak, 2)
        res["mfu_vs_measured_matmul_estimate"] = round(res["model_tflops_per_s_estimate"] / peak, 4)
    else:
        try:
            import psutil

            res["rss_GiB"] = round(psutil.Process().memory_info().rss / 2**30, 2)
        except ImportError:
            pass
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="fp32")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    out = {"env": env_report()}
    if not args.env_only:
        out["train_step"] = bench_train(args)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
