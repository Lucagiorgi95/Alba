"""Muon (orthogonalized momentum) for the 2D/3D weight matrices, AdamW for the rest (PROMPT.md, phase 4).

Muon follows Moonlight (Liu et al. 2025): Nesterov momentum, 5 quintic Newton-Schulz steps in bf16, the update
scaled by 0.2 * sqrt(max(rows, cols)) so that its RMS matches AdamW's and the same learning rate and decoupled
weight decay serve both optimizers. Fused matrices are split before orthogonalization (qkv, q|gate, gate|up, the
indexer's q|k), and the 3D expert tensors are orthogonalized expert by expert (batched)."""
from __future__ import annotations

from collections.abc import Callable

import torch

from .config import AlbaConfig

NS_COEFFS = (3.4445, -4.7750, 2.0315)

MUON_SUFFIXES = (
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "indexer.index_qk_proj.weight",
    "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight",
    "experts.gate_up_proj", "experts.down_proj",
    "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight", "shared_expert.down_proj.weight",
    "ple.key_proj.weight", "ple.value_proj.weight", "mtp.eh_proj.weight",
)
# AdamW without weight decay: embedding tables (the token table is tied to the LM head, the n-gram table is updated
# sparsely) and every 1D/conv parameter (norm gains, A_log, dt_bias, conv kernels).
NO_DECAY_SUFFIXES = ("embed_tokens.weight", "ngram_embedding.weight")


def is_muon(name: str, p: torch.Tensor) -> bool:
    return p.ndim >= 2 and name.endswith(MUON_SUFFIXES)


@torch.no_grad()
def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate U V^T of G = U S V^T on the last two dims (batched), in bf16."""
    a, b, c = NS_COEFFS
    X = G.to(torch.bfloat16)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


def _ortho(G: torch.Tensor, steps: int) -> torch.Tensor:
    rows, cols = G.shape[-2], G.shape[-1]
    return newton_schulz(G, steps) * (0.2 * max(rows, cols) ** 0.5)


def splitter(name: str, c: AlbaConfig) -> Callable[[torch.Tensor, int], torch.Tensor]:
    """The orthogonalization of one parameter's update, with its fused blocks handled separately."""
    if name.endswith("linear_attn.in_proj_qkv.weight"):
        kd, vd = c.linear_num_key_heads * c.linear_key_head_dim, c.linear_num_value_heads * c.linear_value_head_dim

        def f(U, s):
            return torch.cat([_ortho(x, s) for x in U.split([kd, kd, vd], 0)], 0)
        return f
    if name.endswith("self_attn.q_proj.weight"):          # per head: [query | output gate]
        h, hd = c.num_attention_heads, c.head_dim

        def f(U, s):
            V = U.view(h, 2, hd, U.shape[-1])
            q = _ortho(V[:, 0].reshape(h * hd, -1), s).view(h, 1, hd, -1)
            g = _ortho(V[:, 1].reshape(h * hd, -1), s).view(h, 1, hd, -1)
            return torch.cat([q, g], 1).view_as(U)
        return f
    if name.endswith("indexer.index_qk_proj.weight"):
        qd, kd = c.indexer_n_heads * c.indexer_head_dim, c.indexer_head_dim

        def f(U, s):
            return torch.cat([_ortho(x, s) for x in U.split([qd, kd], 0)], 0)
        return f
    if name.endswith("experts.gate_up_proj"):              # [E, 2I, H]: gate rows, then up rows
        def f(U, s):
            g, u = U.chunk(2, dim=1)
            return torch.cat([_ortho(g, s), _ortho(u, s)], 1)
        return f
    return _ortho                                          # plain 2D, or [E, H, I] down_proj (batched)


class Muon(torch.optim.Optimizer):
    def __init__(self, named_params: list[tuple[str, torch.Tensor]], config: AlbaConfig, lr: float = 2e-3,
                 momentum: float = 0.95, weight_decay: float = 0.1, ns_steps: int = 5):
        params = [p for _, p in named_params]
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))
        self.fns = {id(p): splitter(n, config) for n, p in named_params}

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, mom, wd, s = group["lr"], group["momentum"], group["weight_decay"], group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.get("momentum_buffer")
                if buf is None:
                    buf = st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                g = p.grad.float()
                buf.mul_(mom).add_(g)
                update = g.add(buf, alpha=mom)                     # Nesterov
                O = self.fns[id(p)](update, s)
                p.mul_(1 - lr * wd)
                p.add_(O.to(p.dtype), alpha=-lr)


def build_optimizers(model: torch.nn.Module, lr: float, weight_decay: float, momentum: float = 0.95,
                     ns_steps: int = 5, betas=(0.9, 0.95), eps: float = 1e-8, fused: bool = False):
    """(Muon, AdamW, report). Tied parameters are counted once (named_parameters() deduplicates them)."""
    muon, decay, no_decay = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_muon(n, p):
            muon.append((n, p))
        elif p.ndim >= 2 and not n.endswith(NO_DECAY_SUFFIXES) and "conv1d" not in n:
            decay.append((n, p))
        else:
            no_decay.append((n, p))
    m = Muon(muon, model.config, lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
    a = torch.optim.AdamW([{"params": [p for _, p in decay], "weight_decay": weight_decay},
                           {"params": [p for _, p in no_decay], "weight_decay": 0.0}],
                          lr=lr, betas=betas, eps=eps, fused=fused)
    report = {k: {"tensors": len(v), "params": sum(p.numel() for _, p in v)}
              for k, v in (("muon", muon), ("adamw_decay", decay), ("adamw_no_decay", no_decay))}
    return m, a, report
