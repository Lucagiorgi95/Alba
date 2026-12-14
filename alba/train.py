"""Phase 4 pretraining: packed documents, Muon + AdamW, warmup-stable-decay, bf16, exact resume.

    python -m alba.train --config configs/train.yaml [--resume auto|PATH] [--max-steps N]

Data: the uint16 shards of alba_data (one stream per group, EOS after every document). The training set is cut
into non-overlapping windows of seq_len tokens and visited once in a seeded permutation, so the batch of any step
is a pure function of (seed, step): resuming needs only the step counter. Documents inside a window are separated
by seq_idx (state, convolution, attention and the PLE hash restart), and the token after an EOS is not a target.
Logs: <run>/train.jsonl (every log_every steps), <run>/eval.jsonl; checkpoints: <run>/ckpt/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .config import load_config
from .modeling import AlbaForCausalLM, param_report
from .muon import build_optimizers

ROOT = Path(__file__).resolve().parents[1]
EOS = 0


# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------
class PackedWindows:
    def __init__(self, tokens_dir: Path, split: str, seq_len: int, seed: int, shuffle: bool = True):
        manifest = json.loads((tokens_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["eos_id"] == EOS
        self.names = sorted(manifest["groups"])
        self.streams = [np.memmap(tokens_dir / split / f"{g}.bin", dtype=np.uint16, mode="r") for g in self.names]
        self.seq_len = seq_len
        counts = np.array([len(s) // seq_len for s in self.streams], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(counts)])
        self.counts = counts
        n = int(self.offsets[-1])
        self.order = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
        self.manifest = manifest

    def __len__(self) -> int:
        return len(self.order)

    def window(self, i: int) -> tuple[int, np.ndarray]:
        w = int(self.order[i])
        g = int(np.searchsorted(self.offsets, w, side="right") - 1)
        start = (w - int(self.offsets[g])) * self.seq_len
        return g, np.asarray(self.streams[g][start: start + self.seq_len], dtype=np.int64)

    def group_windows(self, g: int, k: int) -> np.ndarray:
        """First k windows of group g (unshuffled): the fixed evaluation slice."""
        k = min(k, int(self.counts[g]))
        return np.stack([np.asarray(self.streams[g][j * self.seq_len:(j + 1) * self.seq_len], dtype=np.int64)
                         for j in range(k)]) if k else np.zeros((0, self.seq_len), np.int64)


def pack_inputs(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """seq_idx (a new document starts after each EOS) and labels with the cross-document targets masked."""
    is_eos = ids == EOS
    seq_idx = F.pad(is_eos[:, :-1].long().cumsum(1), (1, 0))
    labels = ids.masked_fill(F.pad(is_eos[:, :-1], (1, 0), value=False), -100)
    return seq_idx.to(torch.int32), labels


# ---------------------------------------------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------------------------------------------
def wsd_lr(step: int, total: int, peak: float, warmup_frac: float, decay_frac: float, final_frac: float) -> float:
    warm = max(1, int(round(total * warmup_frac)))
    decay_start = int(round(total * (1 - decay_frac)))
    if step < warm:
        return peak * (step + 1) / warm
    if step < decay_start:
        return peak
    t = (step - decay_start) / max(1, total - decay_start)
    return peak * (final_frac + (1 - final_frac) * (1 - t))


# ---------------------------------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------------------------------
def save_ckpt(path: Path, model, muon, adamw, step: int, cfg: dict, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"format": "alba-train-v1", "step": step, "config": model.config.to_dict(), "train_config": cfg,
                "model": model.state_dict(), "muon": muon.state_dict(), "adamw": adamw.state_dict(),
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available() else None}, **extra}, tmp)
    os.replace(tmp, path)


def prune_ckpts(d: Path, keep_last: int) -> None:
    rolling = sorted(d.glob("step_*.pt"))
    for p in rolling[:-keep_last]:
        p.unlink()


def latest_ckpt(d: Path) -> Path | None:
    c = sorted(d.glob("step_*.pt")) + sorted(d.glob("milestone_*.pt"))
    return max(c, key=lambda p: int(p.stem.split("_")[1])) if c else None


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, val: PackedWindows, k: int, micro: int, device, attn_mode: str) -> dict:
    model.eval()
    out, tot_loss, tot_n = {}, 0.0, 0
    for g, name in enumerate(val.names):
        W = val.group_windows(g, k)
        loss_sum, n_sum = 0.0, 0
        for s in range(0, len(W), micro):
            ids = torch.from_numpy(W[s: s + micro]).to(device)
            seq_idx, labels = pack_inputs(ids)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                r = model(ids, labels=labels, seq_idx=seq_idx, attn_mode=attn_mode, use_mtp=False)
            n = int((labels[:, 1:] != -100).sum())
            loss_sum += float(r["lm_loss"]) * n
            n_sum += n
        if n_sum:
            out[name] = loss_sum / n_sum
            tot_loss += loss_sum
            tot_n += n_sum
    out["_all"] = tot_loss / max(1, tot_n)
    model.train()
    return out


# ---------------------------------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--resume", default="auto", help="auto (latest checkpoint of the run, if any), none, or a path")
    ap.add_argument("--max-steps", type=int, help="stop after this step (smoke tests); the schedule is unchanged")
    ap.add_argument("--set", action="append", default=[], help="override KEY=VALUE (YAML value), e.g. lr=1e-3")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    run = ROOT / cfg["out_dir"] / cfg["run_name"]
    ckdir = run / "ckpt"
    run.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg["seed"])
    mcfg = load_config(ROOT / cfg["model_config"], eos_token_id=EOS, **cfg.get("model_overrides", {}))
    model = AlbaForCausalLM(mcfg).to(device).train()
    model.model.gradient_checkpointing = cfg["checkpointing"]
    model.set_gdn_backend(cfg["gdn_backend"])
    muon, adamw, opt_report = build_optimizers(
        model, cfg["lr"], cfg["weight_decay"], cfg["muon_momentum"], cfg["muon_ns_steps"],
        tuple(cfg["adam_betas"]), cfg["adam_eps"], fused=device.type == "cuda")

    tokens = ROOT / cfg["data"] if not Path(cfg["data"]).is_absolute() else Path(cfg["data"])
    L, micro = cfg["seq_len"], cfg["micro_batch"]
    per_step = cfg["batch_tokens"] // L
    accum = per_step // micro
    assert accum * micro * L == cfg["batch_tokens"], "batch_tokens must be micro_batch x seq_len x accumulation"
    train = PackedWindows(tokens, "train", L, cfg["seed"])
    val = PackedWindows(tokens, "val", L, cfg["seed"], shuffle=False)
    total_steps = len(train) // per_step
    if cfg.get("max_tokens"):
        total_steps = min(total_steps, int(cfg["max_tokens"]) // cfg["batch_tokens"])

    step = 0
    ck = latest_ckpt(ckdir) if a.resume == "auto" else (None if a.resume == "none" else Path(a.resume))
    if ck is not None:
        state = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        muon.load_state_dict(state["muon"])
        adamw.load_state_dict(state["adamw"])
        torch.set_rng_state(state["rng"]["torch"])
        if state["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        step = state["step"]
        print(f"resumed from {ck} at step {step}", flush=True)
    if cfg["compile"]:
        # One compiled forward serves 8 layers (GDN/QSA, with and without PLE) x train/eval: past the default limit
        # of 8 recompilations dynamo silently falls back to eager for the rest (seen on the first 4090 smoke run).
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.accumulated_cache_size_limit = 512
        for layer in list(model.model.layers) + ([model.mtp.layer] if model.mtp is not None else []):
            layer.compile()

    meta = {"commit": git_commit(), "config": cfg, "total_steps": total_steps, "accum": accum,
            "train_windows": len(train), "groups": train.names, "optimizers": opt_report,
            "params": param_report(model)["inference_total"], "tokenizer_sha256": train.manifest["tokenizer_sha256"],
            "data_config_sha256": train.manifest["config_sha256"], "resumed_from": str(ck) if ck else None,
            "start_step": step, "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}
    with open(run / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **meta}) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}), flush=True)

    ck_every = max(1, int(total_steps * cfg["ckpt_every_frac"]))
    ms_every = max(1, int(total_steps * cfg["milestone_every_frac"]))
    stop = {"flag": False}

    def on_signal(sig, frame):
        stop["flag"] = True
        print(f"signal {sig}: checkpoint after this step", flush=True)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    params = [p for p in model.parameters() if p.requires_grad]
    logf = open(run / "train.jsonl", "a", encoding="utf-8")
    evalf = open(run / "eval.jsonl", "a", encoding="utf-8")
    t_last, bad, timed = time.time(), 0, 0
    sums, n_acc = torch.zeros(4, device=device), 0
    end = total_steps if a.max_steps is None else min(total_steps, a.max_steps)
    while step < end:
        lr = wsd_lr(step, total_steps, cfg["lr"], cfg["warmup_frac"], cfg["decay_frac"], cfg["final_lr_frac"])
        for opt in (muon, adamw):
            for g in opt.param_groups:
                g["lr"] = lr
        load = None
        for m in range(accum):
            base = (step * accum + m) * micro
            ids = torch.from_numpy(np.stack([train.window(base + j)[1] for j in range(micro)]))
            ids = ids.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else ids
            seq_idx, labels = pack_inputs(ids)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                r = model(ids, labels=labels, seq_idx=seq_idx, attn_mode=cfg["attn_mode"])
            (r["loss"] / accum).backward()
            parts = [r["loss"], r["lm_loss"], r.get("mtp_loss", r["loss"].new_zeros(())), r["aux_loss"]]
            sums = sums + torch.stack([x.detach().float() for x in parts]) / accum    # no host sync per micro-step
            tpe = r["router_stats"].tokens_per_expert.detach()
            load = tpe if load is None else load + tpe
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"]))
        if not math.isfinite(gnorm):
            bad += 1
            muon.zero_grad(set_to_none=True)
            adamw.zero_grad(set_to_none=True)
            print(f"step {step}: non-finite gradient norm, step skipped ({bad} in a row)", flush=True)
            if bad >= 10:
                raise RuntimeError("10 non-finite steps in a row: stopping (last checkpoint is intact)")
            step += 1
            continue
        bad = 0
        muon.step()
        adamw.step()
        muon.zero_grad(set_to_none=True)
        adamw.zero_grad(set_to_none=True)
        step += 1
        n_acc += 1
        timed += 1

        if step % cfg["log_every"] == 0 or step == end:
            dt = time.time() - t_last
            toks = timed * cfg["batch_tokens"]
            frac = (load / load.sum()).float()
            mean = (sums / n_acc).tolist()
            rec = {"step": step, "tokens": step * cfg["batch_tokens"], "lr": lr,
                   "loss": mean[0], "lm_loss": mean[1], "mtp_loss": mean[2],
                   "aux_loss": mean[3], "grad_norm": gnorm, "tok_per_s": round(toks / dt, 1),
                   "expert_load_max": round(float(frac.max() * len(frac)), 3),
                   "expert_load_min": round(float(frac.min() * len(frac)), 3),
                   "mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(json.dumps(rec), flush=True)
            t_last, timed = time.time(), 0
            sums, n_acc = torch.zeros(4, device=device), 0

        if step % cfg["eval_every"] == 0 or step == end:
            ev = evaluate(model, val, cfg["eval_windows_per_group"], micro, device, cfg["attn_mode"])
            evalf.write(json.dumps({"step": step, "tokens": step * cfg["batch_tokens"], **ev}) + "\n")
            evalf.flush()
            print(f"eval step {step}: {ev['_all']:.4f}", flush=True)
            t_last, timed = time.time(), 0

        milestone = step % ms_every == 0 or step == total_steps
        if milestone or step % ck_every == 0 or stop["flag"] or step == end:
            name = f"milestone_{step:06d}.pt" if milestone else f"step_{step:06d}.pt"
            save_ckpt(ckdir / name, model, muon, adamw, step, cfg, {"commit": meta["commit"]})
            prune_ckpts(ckdir, cfg["keep_last"])
            t_last, timed = time.time(), 0
        if stop["flag"]:
            print(f"stopped at step {step}", flush=True)
            break
    logf.close()
    evalf.close()


if __name__ == "__main__":
    main()
