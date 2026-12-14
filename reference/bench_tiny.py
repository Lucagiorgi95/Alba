"""Tiny-scale ablations of the Alba design on CPU (indicative only: ~0.2-1M-parameter models).

  python reference/bench_tiny.py lm   <variant> <steps>   # byte-level LM on tinyshakespeare
  python reference/bench_tiny.py mqar <variant> <steps>   # multi-query associative recall
Writes reference/results/<exp>_<variant>.json; the LM data goes in reference/data/ (git-ignored)
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

from alba_ref import AlbaConfig, AlbaForCausalLM, param_report

torch.set_num_threads(1)
EXP, VAR, STEPS = sys.argv[1], sys.argv[2], int(sys.argv[3])
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)
DATA = HERE / "data" / "tinyshakespeare.txt"
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def tiny_cfg(**kw):
    base = dict(vocab_size=256, hidden_size=128, num_unique_layers=4, num_loops=1, num_attention_heads=2,
                num_key_value_heads=1, head_dim=64, partial_rotary_factor=0.5, indexer_n_heads=2,
                indexer_head_dim=64, indexer_budget=2048, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=32, linear_value_head_dim=32, gdn_chunk_size=32, num_experts=8,
                num_experts_per_tok=2, moe_intermediate_size=128, shared_expert_intermediate_size=128,
                hc_lowrank=16, ple_layer_ids=(2,), ngram_size=3, heads_per_ngram=4, ngram_vocab_size_base=2003,
                eos_token_id=0, num_mtp_layers=1, rope_theta=10000.0)
    base.update(kw)
    return AlbaConfig(**base)


LM_VARIANTS = {
    "L4_R1_noPLE": dict(num_loops=1, ple_layer_ids=()),
    "L4_R1_PLE": dict(num_loops=1),
    "L4_R2_PLE": dict(num_loops=2),
    "L4_R3_PLE": dict(num_loops=3),
    "L8_R1_PLE": dict(num_unique_layers=8, num_loops=1),
    "L4_R3_PLE_noAttn": dict(num_loops=3, layer_pattern="GGGG"),
    "L4_R3_PLE_init": dict(num_loops=3),          # + output projections scaled by 1/sqrt(R) at init
}
MQAR_VARIANTS = {
    "attn_3to1": dict(layer_pattern="GGGA"),        # 8 layers -> 2 attention layers
    "attn_7to1": dict(layer_pattern="GGGGGGGA"),    # 8 layers -> 1 attention layer
    "attn_none": dict(layer_pattern="GGGG"),        # 8 layers -> 0 attention layers
}


def run_lm():
    if not DATA.exists():
        sys.exit(f"Manca {DATA}: scaricalo da {DATA_URL}")
    raw = DATA.read_bytes()
    data = torch.tensor(list(raw), dtype=torch.long)
    n = int(0.9 * len(data))
    train, val = data[:n], data[n:]
    cfg = tiny_cfg(**LM_VARIANTS[VAR])
    B, T = 8, 128
    g = torch.Generator().manual_seed(0)

    def batch(src, gen):
        ix = torch.randint(0, len(src) - T - 1, (B,), generator=gen)
        return torch.stack([src[i: i + T] for i in ix])

    torch.manual_seed(0)
    model = AlbaForCausalLM(cfg)
    if VAR.endswith("_init"):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n.endswith(("out_proj.weight", "o_proj.weight", "down_proj.weight", "mlp.down_proj")):
                    p.mul_(cfg.num_loops ** -0.5)
    rep = param_report(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    warm = 30
    sched = lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    t0 = time.time()
    curve = []
    for step in range(STEPS):
        for gr in opt.param_groups:
            gr["lr"] = 3e-3 * sched(step)
        x = batch(train, g)
        out = model(x, labels=x)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == STEPS - 1:
            curve.append((step, round(float(out["lm_loss"].detach()), 4)))
    train_s = time.time() - t0
    model.eval()
    gv = torch.Generator().manual_seed(123)
    with torch.no_grad():
        losses = [float(model(xv, labels=xv)["lm_loss"]) for xv in (batch(val, gv) for _ in range(16))]
    vl = sum(losses) / len(losses)
    return {"exp": "lm", "variant": VAR, "steps": STEPS, "tokens_seen": STEPS * B * T,
            "unique_params": rep["inference_total"], "active_compute_per_token": rep["active_compute_per_token"],
            "val_loss_nats": round(vl, 4), "val_bpc": round(vl / math.log(2), 4),
            "train_seconds": round(train_s, 1), "train_tokens_per_s": round(STEPS * B * T / train_s, 1),
            "curve": curve, "config": {k: v for k, v in LM_VARIANTS[VAR].items()}}


def run_mqar():
    cfg = tiny_cfg(hidden_size=64, num_unique_layers=8, head_dim=32, indexer_head_dim=32,
                   linear_key_head_dim=16, linear_value_head_dim=16, gdn_chunk_size=32, num_experts=4,
                   moe_intermediate_size=64, shared_expert_intermediate_size=64, hc_lowrank=8,
                   ple_layer_ids=(), num_mtp_layers=0, **MQAR_VARIANTS[VAR])
    K, Q, B = 16, 16, 16
    T = 2 * K + 2 * Q

    def batch(gen):
        keys = torch.stack([torch.randperm(126, generator=gen)[:K] + 1 for _ in range(B)])       # 1..126
        vals = torch.randint(128, 256, (B, K), generator=gen)
        qi = torch.randint(0, K, (B, Q), generator=gen)
        qk, qv = keys.gather(1, qi), vals.gather(1, qi)
        ctx = torch.stack([keys, vals], -1).reshape(B, 2 * K)
        qs = torch.stack([qk, qv], -1).reshape(B, 2 * Q)
        x = torch.cat([ctx, qs], 1)
        lab = torch.full_like(x, -100)
        lab[:, 2 * K + 1::2] = qv                                  # predict the value after each query key
        return x, lab

    torch.manual_seed(0)
    model = AlbaForCausalLM(cfg)
    rep = param_report(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    curve = []
    for step in range(STEPS):
        lr = 3e-3 * min(1.0, (step + 1) / 50)
        for gr in opt.param_groups:
            gr["lr"] = lr
        x, lab = batch(g)
        out = model(x, labels=lab)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 100 == 0 or step == STEPS - 1:
            curve.append((step, round(float(out["lm_loss"].detach()), 4)))
    model.eval()
    gv = torch.Generator().manual_seed(999)
    correct = total = 0
    with torch.no_grad():
        for _ in range(8):
            x, lab = batch(gv)
            pred = model(x)["logits"][:, :-1].argmax(-1)
            tgt = lab[:, 1:]
            msk = tgt != -100
            correct += int((pred[msk] == tgt[msk]).sum())
            total += int(msk.sum())
    return {"exp": "mqar", "variant": VAR, "steps": STEPS, "pairs": K, "queries": Q, "seq_len": T,
            "attention_layers": sum(1 for i in range(cfg.num_unique_layers) if cfg.layer_kind(i) == "A"),
            "unique_params": rep["inference_total"], "accuracy": round(correct / total, 4),
            "chance": round(1 / 128, 4), "train_seconds": round(time.time() - t0, 1), "curve": curve}


res = run_lm() if EXP == "lm" else run_mqar()
with open(RES / f"{EXP}_{VAR}.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "curve"}))
