"""Alba-150M: the training model (looped Qwen4-style hybrid).

Semantics are ported from transformers `models/qwen4_moe/modeling_qwen4_moe.py` (v5.27.1) and must stay
numerically equal to it once the loop is unrolled (tests/test_export_parity.py). Parameter names are the HF
*runtime* names, so the export is an index remap: physical layer i of loop r becomes HF layer r * U + i.

Differences from the official HF module, all invisible to the exported model:
  * a weight-tied loop: `num_unique_layers` physical layers applied `num_loops` times, PLE only in loop 0;
  * separate recurrent/KV state per loop (an `AlbaCache` slot per logical layer);
  * packed documents (`seq_idx`): GDN state, both causal convolutions, attention, RoPE positions and the
    n-gram hash all restart at every document;
  * kernels picked for a GPU without Triton: chunked delta rule with `solve_triangular`, grouped GEMM MoE,
    SDPA attention; dense attention mode for pretraining (the QSA indexer is trained in Phase 5);
  * training-only extras: MTP block, indexer KL, MoE load-balancing statistics, activation checkpointing.
"""
from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import AlbaConfig

try:    # Triton kernels of flash-linear-attention: Linux + NVIDIA/AMD GPU only (`pip install -e ".[fla]"`)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as _fla_recurrent
except Exception:  # ImportError on Windows/CPU, or a Triton/driver problem: the PyTorch kernels stay available
    _fla_chunk = _fla_recurrent = None

GDN_BACKENDS = ("auto", "torch", "fla")


def fla_available() -> bool:
    return _fla_chunk is not None

# A decay this negative zeroes the carried state (exp(-60) ~ 1e-26) while keeping fp32 cumsums exact enough.
DOC_RESET_LOG_DECAY = -60.0


def _act(name: str):
    return {"silu": F.silu, "sigmoid": torch.sigmoid}[name]


# ======================================================================================================
# norms
# ======================================================================================================
class RMSNorm(nn.Module):
    """Zero-centred RMSNorm (stored w, applied as 1 + w), optionally per group (HF Qwen4MoeTextRMSNorm)."""

    def __init__(self, dim: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.group_size = group_size
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.group_size is not None:
            xf = xf.reshape(*xf.shape[:-1], -1, self.group_size)
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            y = y.flatten(-2)
        return (y * (1.0 + self.weight.float())).type_as(x)


class RMSNormGated(nn.Module):
    """norm(x) * act(gate), weight initialised to ones (HF Qwen4MoeTextRMSNormGated)."""

    def __init__(self, dim: int, eps: float = 1e-6, activation: str = "sigmoid"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.activation = activation

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        y = self.weight * xf.to(dtype)
        y = y * _act(self.activation)(gate.float())
        return y.to(dtype)


# ======================================================================================================
# rotary embedding (M-RoPE on text-only positions == 1-D RoPE on the rotary dims)
# ======================================================================================================
def rope_tables(positions: torch.Tensor, rot_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """positions [B, T] (int) -> cos, sin [B, T, rot_dim] in fp32 (rotate-half layout)."""
    inv = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, device=positions.device, dtype=torch.float32) / rot_dim))
    ang = positions.float()[..., None] * inv
    emb = torch.cat([ang, ang], dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, H, T, D]; cos/sin [B, T, r] rotate the first r dims of D."""
    r = cos.shape[-1]
    cos, sin = cos[:, None].to(x.dtype), sin[:, None].to(x.dtype)
    xr, xp = x[..., :r], x[..., r:]
    return torch.cat([xr * cos + _rotate_half(xr) * sin, xp], dim=-1)


# ======================================================================================================
# causal depthwise convolution with optional state and document resets
# ======================================================================================================
def causal_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    activation: str | None,
    state: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """x [B, C, T], weight [C, K]. Returns (y [B, C, T], new_state [B, C, (K-1)*dilation]).

    Matches HF `causal_conv1d_fn` (zero left padding) and `causal_conv1d_update` (cached history)."""
    B, C, T = x.shape
    K = weight.shape[-1]
    P = (K - 1) * dilation
    x = x.to(weight.dtype)
    if state is not None:
        xx = torch.cat([state.to(x.dtype), x], dim=-1)
    else:
        xx = F.pad(x, (P, 0))
    if seq_idx is None:
        y = F.conv1d(xx, weight.unsqueeze(1), groups=C, dilation=dilation)
    else:
        if state is not None:
            raise ValueError("seq_idx (packed documents) is a training feature: no cache allowed")
        y = torch.zeros_like(x)
        for k in range(K):
            s = (K - 1 - k) * dilation
            xs = xx[..., k * dilation: k * dilation + T]
            if s > 0:
                prev = F.pad(seq_idx, (s, 0), value=-1)[:, :T]
                xs = xs * (prev == seq_idx).to(xs.dtype)[:, None, :]
            y = y + xs * weight[:, k, None]
    if activation is not None:
        y = _act(activation)(y)
    new_state = xx[..., xx.shape[-1] - P:] if P > 0 else xx[..., :0]
    return y, new_state


# ======================================================================================================
# gated delta rule kernels (fp32)
# ======================================================================================================
def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def _expand_heads(q: torch.Tensor, k: torch.Tensor, hv: int) -> tuple[torch.Tensor, torch.Tensor]:
    hk = k.shape[2]
    if hk != hv:
        q, k = q.repeat_interleave(hv // hk, dim=2), k.repeat_interleave(hv // hk, dim=2)
    return q, k


def chunk_gated_delta_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    chunk_size: int = 64, initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked (WY / UT-transform) gated delta rule, as HF `torch_chunk_gated_delta_rule` with q/k L2-norm.

    q, k [B, T, Hk, Dk]; v [B, T, Hv, Dv]; g, beta [B, T, Hv]. Returns o [B, T, Hv, Dv] (input dtype) and
    the final state [B, Hv, Dk, Dv] (fp32)."""
    dtype = q.dtype
    B, T, _, Dk = k.shape
    Hv, Dv = v.shape[-2:]
    q, k = _expand_heads(q, k, Hv)
    q, k, v, beta, g = (t.transpose(1, 2).float().contiguous() for t in (q, k, v, beta, g))
    q, k = l2norm(q), l2norm(k)
    q = q * Dk ** -0.5
    C = chunk_size
    pad = (C - T % C) % C
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    N = (T + pad) // C
    v_beta = v * beta[..., None]
    k_beta = k * beta[..., None]
    q, k, k_beta, v_beta = (t.reshape(B, Hv, N, C, t.shape[-1]) for t in (q, k, k_beta, v_beta))
    cum = g.reshape(B, Hv, N, C).cumsum(-1)
    upper = torch.ones(C, C, dtype=torch.bool, device=q.device).triu(1)
    pair = (cum[..., :, None] - cum[..., None, :]).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    new_v = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut, k_beta * cum.exp()[..., None], upper=False, unitriangular=True)
    S = (torch.zeros(B, Hv, Dk, Dv, device=q.device, dtype=torch.float32) if initial_state is None
         else initial_state.float())
    qd = q * cum.exp()[..., None]
    kd = k * (cum[..., -1:] - cum).exp()[..., None]
    chunk_decay = cum[..., -1].exp()[..., None, None]
    outs = []
    for i in range(N):
        vn = new_v[:, :, i] - k_cum[:, :, i] @ S
        outs.append(qd[:, :, i] @ S + intra[:, :, i] @ vn)
        S = S * chunk_decay[:, :, i] + kd[:, :, i].transpose(-1, -2) @ vn
    o = torch.stack(outs, dim=2).reshape(B, Hv, N * C, Dv)[:, :, :T]
    return o.transpose(1, 2).contiguous().to(dtype), S


def recurrent_gated_delta_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-by-token gated delta rule (HF `torch_recurrent_gated_delta_rule`); same I/O as the chunked one."""
    dtype = q.dtype
    B, T, _, Dk = k.shape
    Hv, Dv = v.shape[-2:]
    q, k = _expand_heads(q, k, Hv)
    q, k, v, beta, g = (t.transpose(1, 2).float().contiguous() for t in (q, k, v, beta, g))
    q, k = l2norm(q), l2norm(k)
    q = q * Dk ** -0.5
    S = (torch.zeros(B, Hv, Dk, Dv, device=q.device, dtype=torch.float32) if initial_state is None
         else initial_state.float())
    outs = []
    for t in range(T):
        S = S * g[:, :, t].exp()[..., None, None]
        kv_mem = (S * k[:, :, t, :, None]).sum(-2)
        delta = (v[:, :, t] - kv_mem) * beta[:, :, t, None]
        S = S + k[:, :, t, :, None] * delta[:, :, None, :]
        outs.append((S * q[:, :, t, :, None]).sum(-2))
    o = torch.stack(outs, dim=2)
    return o.transpose(1, 2).contiguous().to(dtype), S


# ======================================================================================================
# Gated DeltaNet
# ======================================================================================================
class GatedDeltaNet(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.hk, self.hv = c.linear_num_key_heads, c.linear_num_value_heads
        self.dk, self.dv = c.linear_key_head_dim, c.linear_value_head_dim
        self.key_dim, self.value_dim = self.hk * self.dk, self.hv * self.dv
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.chunk_size = c.gdn_chunk_size
        self.activation = c.hidden_act
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, c.linear_conv_kernel_dim, groups=self.conv_dim,
                                bias=False, padding=c.linear_conv_kernel_dim - 1)
        self.dt_bias = nn.Parameter(torch.ones(self.hv))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.hv).uniform_(0.01, 16)))
        self.norm = RMSNormGated(self.dv, eps=c.rms_norm_eps, activation=c.output_gate_type)
        self.out_proj = nn.Linear(self.value_dim, c.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(c.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(c.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(c.hidden_size, self.hv, bias=False)
        self.in_proj_a = nn.Linear(c.hidden_size, self.hv, bias=False)
        self.force_recurrent = False          # tests: token-by-token kernel everywhere
        # GDN_BACKENDS; auto = FLA on a GPU when it is installed. ALBA_GDN_BACKEND sets the default (tests: torch)
        self.backend = os.environ.get("ALBA_GDN_BACKEND", "auto")

    def _use_fla(self, x: torch.Tensor) -> bool:
        if self.backend == "torch" or self.force_recurrent:
            return False
        if self.backend == "fla":
            if not fla_available() or x.device.type != "cuda":
                raise RuntimeError("gdn backend 'fla' needs flash-linear-attention and a GPU")
            return True
        return fla_available() and x.device.type == "cuda"

    def forward(self, x: torch.Tensor, state: dict | None = None, seq_idx: torch.Tensor | None = None):
        B, T, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        z = self.in_proj_z(x).reshape(B, T, self.hv, self.dv)
        b, a = self.in_proj_b(x), self.in_proj_a(x)
        qkv, conv_state = causal_conv(qkv, self.conv1d.weight.squeeze(1), 1, self.activation,
                                      None if state is None else state.get("conv"), seq_idx)
        q, k, v = torch.split(qkv.transpose(1, 2), [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, T, self.hk, self.dk)
        k = k.reshape(B, T, self.hk, self.dk)
        v = v.reshape(B, T, self.hv, self.dv)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        init = None if state is None else state.get("rec")
        if self._use_fla(x):
            o, S = self._fla(q, k, v, g, beta, init, state is not None, seq_idx)
        else:
            if seq_idx is not None:
                start = F.pad(seq_idx[:, 1:] != seq_idx[:, :-1], (1, 0), value=False)
                g = g + start[..., None].float() * DOC_RESET_LOG_DECAY
            o, S = self._torch(q, k, v, g, beta, init, state is not None and T == 1)
        if state is not None:
            state["conv"], state["rec"] = conv_state.detach(), S.detach()
        o = self.norm(o.reshape(-1, self.dv), z.reshape(-1, self.dv)).reshape(B, T, self.value_dim)
        return self.out_proj(o)

    def _fla(self, q, k, v, g, beta, init, want_state: bool, seq_idx):
        """flash-linear-attention: same math (L2-normed q/k, scale Dk^-0.5, GVA, [N, Hv, Dk, Dv] state).
        Packed documents become variable-length sequences (cu_seqlens) instead of a decay reset."""
        B, T = q.shape[:2]
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else v.dtype
        q, k, v, beta = (t.to(dt) for t in (q, k, v, beta))
        with torch.autocast(device_type="cuda", enabled=False):
            if init is not None and T == 1:
                o, S = _fla_recurrent(q, k, v, g=g, beta=beta, scale=self.dk ** -0.5, initial_state=init,
                                      output_final_state=True, use_qk_l2norm_in_kernel=True)
                return o, S
            if seq_idx is None:
                return _fla_chunk(q, k, v, g, beta, scale=self.dk ** -0.5, initial_state=init,
                                  output_final_state=want_state, use_qk_l2norm_in_kernel=True)
            if init is not None:
                raise ValueError("seq_idx (packed documents) is a training feature: no cache allowed")
            starts = F.pad(seq_idx[:, 1:] != seq_idx[:, :-1], (1, 0), value=True).reshape(-1)
            cu = torch.cat([starts.nonzero().reshape(-1), starts.new_tensor([B * T], dtype=torch.long)])
            flat = [t.reshape(1, B * T, *t.shape[2:]) for t in (q, k, v, g, beta)]
            o, S = _fla_chunk(*flat, scale=self.dk ** -0.5, use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
            return o.reshape(B, T, *o.shape[2:]), S

    def _torch(self, q, k, v, g, beta, init, decode: bool):
        with torch.autocast(device_type=q.device.type, enabled=False):
            if self.force_recurrent or decode:
                return recurrent_gated_delta_rule(q, k, v, g, beta, init)
            return chunk_gated_delta_rule(q, k, v, g, beta, self.chunk_size, init)


# ======================================================================================================
# QSA: indexer + gated attention
# ======================================================================================================
class QSAIndexer(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.n_heads, self.head_dim = c.indexer_n_heads, c.indexer_head_dim
        self.budget, self.ratio = c.indexer_budget, c.indexer_compress_ratio
        self.index_qk_proj = nn.Linear(c.hidden_size, (self.n_heads + c.indexer_kv_heads) * self.head_dim, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim, eps=c.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.head_dim, eps=c.rms_norm_eps)

    def project(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, T, d] -> roped queries [B, h, T, D] and raw keys [B, T, D] (pooled later, by block)."""
        B, T, _ = x.shape
        q, k = torch.split(self.index_qk_proj(x), [self.n_heads * self.head_dim, self.head_dim], dim=-1)
        q = self.q_layernorm(q.reshape(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        return apply_rope(q, cos, sin), k

    def block_keys(self, k_raw: torch.Tensor, cos_all: torch.Tensor, sin_all: torch.Tensor) -> torch.Tensor:
        """Complete blocks only: mean -> norm -> RoPE at the block's first position. -> [B, G, D]."""
        B, Tk, D = k_raw.shape
        r = self.ratio
        G = Tk // r
        kb = k_raw[:, : G * r].reshape(B, G, r, D).float().mean(2).to(k_raw.dtype)
        kb = self.k_layernorm(kb)
        cos_b, sin_b = cos_all[:, 0: G * r: r], sin_all[:, 0: G * r: r]
        return apply_rope(kb[:, None], cos_b, sin_b)[:, 0]

    def scores(self, q: torch.Tensor, kb: torch.Tensor, past: int) -> torch.Tensor:
        """[B, T, G] = sum_h relu(q_h . k_g) / sqrt(D); -inf on blocks not complete-and-causal for the query."""
        s = torch.einsum("bhtd,bgd->bthg", q.float(), kb.float()).relu().sum(2) / math.sqrt(self.head_dim)
        T, G = s.shape[1], s.shape[2]
        pos = torch.arange(past, past + T, device=s.device)
        visible = torch.arange(G, device=s.device)[None, :] < ((pos + 1) // self.ratio)[:, None]
        return s.masked_fill(~visible, float("-inf"))

    def token_mask(self, s: torch.Tensor, past: int, Tk: int) -> torch.Tensor:
        """Selected complete blocks (top budget/ratio) + the query's unfinished block: bool [B, T, Tk]."""
        B, T, G = s.shape
        r, nb = self.ratio, self.budget // self.ratio
        pos = torch.arange(past, past + T, device=s.device)
        j = torch.arange(Tk, device=s.device)
        complete = ((pos + 1) // r) * r
        tail = (j[None, :] >= complete[:, None]) & (j[None, :] <= pos[:, None])
        if G <= nb:
            sel = torch.isfinite(s)
        else:
            top = s.topk(nb, dim=-1).indices
            sel = torch.zeros_like(s, dtype=torch.bool).scatter_(-1, top, True) & torch.isfinite(s)
        mask = torch.zeros(B, T, Tk, dtype=torch.bool, device=s.device)
        mask[..., : G * r] = sel.repeat_interleave(r, dim=-1)
        return mask | tail[None]


class Attention(nn.Module):
    """Gated GQA softmax attention restricted to the tokens chosen by the QSA indexer."""

    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.h, self.hkv, self.hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.budget = c.indexer_budget
        self.q_proj = nn.Linear(c.hidden_size, self.h * self.hd * 2, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, self.hkv * self.hd, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, self.hkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.h * self.hd, c.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.hd, eps=c.rms_norm_eps)
        self.k_norm = RMSNorm(self.hd, eps=c.rms_norm_eps)
        self.indexer = QSAIndexer(c)

    def forward(self, x: torch.Tensor, ctx: "ForwardContext", state: dict | None = None):
        B, T, _ = x.shape
        past = 0 if state is None or "k" not in state else state["k"].shape[2]
        cos_all, sin_all = ctx.cos, ctx.sin
        cos, sin = cos_all[:, past: past + T], sin_all[:, past: past + T]
        qg = self.q_proj(x).view(B, T, self.h, 2 * self.hd)
        q, gate = qg[..., : self.hd], qg[..., self.hd:].reshape(B, T, self.h * self.hd)
        q = apply_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_norm(self.k_proj(x).view(B, T, self.hkv, self.hd)).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(B, T, self.hkv, self.hd).transpose(1, 2)
        Tk = past + T
        sparse = ctx.attn_mode == "sparse" and Tk > self.budget
        need_index = sparse or ctx.collect_kl or state is not None
        s = None
        if need_index:
            xi = x.detach()                                  # the indexer never receives LM gradient
            iq, ik = self.indexer.project(xi, cos, sin)
            if state is not None:
                if "k" in state:
                    k, v = torch.cat([state["k"], k], 2), torch.cat([state["v"], v], 2)
                    ik = torch.cat([state["ik"], ik], 1)
                state["k"], state["v"], state["ik"] = k.detach(), v.detach(), ik.detach()
            if sparse or ctx.collect_kl:
                if ctx.seq_idx is not None and sparse:
                    raise NotImplementedError("sparse QSA on packed documents: train long context on single docs")
                kb = self.indexer.block_keys(ik, cos_all[:, :Tk], sin_all[:, :Tk])
                s = self.indexer.scores(iq, kb, past)
        allowed = None                                       # None == plain causal, no offset
        if sparse:
            allowed = self.indexer.token_mask(s.detach(), past, Tk)
        elif past > 0 or ctx.seq_idx is not None:
            qpos = torch.arange(past, Tk, device=x.device)
            allowed = (torch.arange(Tk, device=x.device)[None, :] <= qpos[:, None])[None]
            if ctx.seq_idx is not None:
                allowed = allowed & (ctx.seq_idx[:, :, None] == ctx.seq_idx[:, None, :])
        if allowed is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.hd ** -0.5, enable_gqa=True)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None], scale=self.hd ** -0.5,
                                               enable_gqa=True)
        o = o.transpose(1, 2).reshape(B, T, self.h * self.hd) * torch.sigmoid(gate)
        kl = None
        if ctx.collect_kl and s is not None and s.shape[-1] > 0:
            kl = self._indexer_kl(q.detach(), k.detach(), allowed, s, past, sparse and ctx.kl_selected_only)
        return self.o_proj(o), kl

    def _indexer_kl(self, q, k, allowed, s, past, selected_only):
        """KL(teacher || indexer). Teacher: head-mean attention probabilities, max-pooled per block."""
        B, H, T, _ = q.shape
        Tk = k.shape[2]
        r = self.indexer.ratio
        G = s.shape[-1]
        with torch.no_grad():
            kr = k.repeat_interleave(H // k.shape[1], dim=1).float()
            att = (q.float() @ kr.transpose(-1, -2)) * self.hd ** -0.5
            if allowed is None:
                allowed = torch.ones(T, Tk, dtype=torch.bool, device=q.device).tril(past)[None]
            att = att.masked_fill(~allowed[:, None], float("-inf")).softmax(-1).mean(1)       # [B, T, Tk]
            tp = att[..., : G * r].reshape(B, T, G, r).amax(-1)
            valid = torch.isfinite(s)
            if selected_only:
                valid = valid & allowed[..., : G * r].reshape(-1, T, G, r).any(-1)
            tp = tp.masked_fill(~valid, 0)
            tp = tp / tp.sum(-1, keepdim=True).clamp_min(1e-9)
            rows = valid.any(-1)
        logq = s.masked_fill(~valid, -1e9).log_softmax(-1)
        kl = (tp * (tp.clamp_min(1e-9).log() - logq)).sum(-1)
        return kl[rows].mean() if bool(rows.any()) else s.new_zeros(())


# ======================================================================================================
# MoE
# ======================================================================================================
class MLP(nn.Module):
    def __init__(self, d: int, f: int, act: str = "silu"):
        super().__init__()
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(_act(self.act)(self.gate_proj(x)) * self.up_proj(x))


class TopKRouter(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.top_k, self.norm_topk_prob = c.num_experts_per_tok, c.norm_topk_prob
        self.weight = nn.Parameter(torch.zeros(c.num_experts, c.hidden_size))

    def forward(self, x: torch.Tensor):
        logits = F.linear(x, self.weight)
        probs = logits.softmax(-1, dtype=torch.float)
        top_v, top_i = probs.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_v = top_v / top_v.sum(-1, keepdim=True)
        return logits, top_v.to(logits.dtype), top_i


class Experts(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.num_experts, self.act = c.num_experts, c.hidden_act
        self.gate_up_proj = nn.Parameter(torch.empty(c.num_experts, 2 * c.moe_intermediate_size, c.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(c.num_experts, c.hidden_size, c.moe_intermediate_size))
        self.use_grouped_mm = True

    def forward(self, x: torch.Tensor, top_i: torch.Tensor, top_w: torch.Tensor) -> torch.Tensor:
        N, d = x.shape
        k = top_i.shape[-1]
        flat = top_i.reshape(-1)
        order = flat.argsort(stable=True)
        tok = order // k
        counts = torch.bincount(flat, minlength=self.num_experts)
        xs = x[tok]
        w_gu, w_dn = self.gate_up_proj, self.down_proj
        if torch.is_autocast_enabled(x.device.type):
            dt = torch.get_autocast_dtype(x.device.type)
            xs, w_gu, w_dn = xs.to(dt), w_gu.to(dt), w_dn.to(dt)
        y = None
        if self.use_grouped_mm and x.is_cuda and hasattr(torch, "_grouped_mm"):
            try:
                offs = counts.cumsum(0).to(torch.int32)
                gu = torch._grouped_mm(xs, w_gu.transpose(-2, -1), offs=offs)
                g, u = gu.chunk(2, dim=-1)
                y = torch._grouped_mm(_act(self.act)(g) * u, w_dn.transpose(-2, -1), offs=offs)
            except RuntimeError as e:                       # e.g. a GPU arch or dtype this torch build lacks
                warnings.warn(f"torch._grouped_mm unavailable ({str(e).splitlines()[0]}): looping over experts")
                self.use_grouped_mm = False
                y = None
        if y is None:
            outs, start = [], 0
            for e, n in enumerate(counts.tolist()):
                if n:
                    g, u = F.linear(xs[start: start + n], w_gu[e]).chunk(2, dim=-1)
                    outs.append(F.linear(_act(self.act)(g) * u, w_dn[e]))
                start += n
            y = torch.cat(outs) if outs else xs.new_zeros(0, d)
        y = y * top_w.reshape(-1)[order, None].to(y.dtype)
        out = torch.zeros(N, d, device=x.device, dtype=y.dtype)
        return out.index_add_(0, tok, y)


class SparseMoeBlock(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.gate = TopKRouter(c)
        self.experts = Experts(c)
        self.shared_expert = MLP(c.hidden_size, c.shared_expert_intermediate_size, c.hidden_act)
        self.shared_expert_gate = nn.Linear(c.hidden_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, d = x.shape
        xf = x.reshape(-1, d)
        shared = self.shared_expert(xf)
        logits, top_w, top_i = self.gate(xf)
        routed = self.experts(xf, top_i, top_w)
        out = routed + (torch.sigmoid(self.shared_expert_gate(xf)) * shared).to(routed.dtype)
        return out.reshape(B, T, d), logits


# ======================================================================================================
# hyper-connections (gated residual over hc_count streams)
# ======================================================================================================
class GatedResidual(nn.Module):
    def __init__(self, c: AlbaConfig, use_combine: bool = True):
        super().__init__()
        self.n, self.d = c.hc_count, c.hidden_size
        D = self.n * self.d
        self.hc_norm = RMSNorm(D, group_size=self.d, eps=c.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(D, c.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(c.hc_lowrank, D, bias=False)
        self.block_inject_weight = nn.Linear(D, self.n, bias=False) if use_combine else None

    def forward(self, H: torch.Tensor):
        Hn = self.hc_norm(H)
        w = F.silu(self.input_mix_weight_down(Hn) / self.n)
        w = torch.sigmoid(self.input_mix_weight_up(w)).unflatten(-1, (self.n, self.d))
        mixed = (w * Hn.unflatten(-1, (self.n, self.d))).mean(-2)
        if self.block_inject_weight is None:
            return mixed
        return mixed, 2 * torch.sigmoid(self.block_inject_weight(Hn) / self.n)

    @staticmethod
    def combine(H: torch.Tensor, y: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        return H + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


# ======================================================================================================
# PLE: hashed n-gram embedding injected into every hyper-connection stream
# ======================================================================================================
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(v: int) -> int:
    v = (v + _SPLITMIX_GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _SPLITMIX_M1) & _MASK64
    v = ((v ^ (v >> 27)) * _SPLITMIX_M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def build_layer_multipliers(vocab: int, ngram_size: int, ple_index: int, seed: int) -> list[int]:
    half = max(1, (((1 << 63) - 1) // max(vocab, 1)) // 2)
    base = seed + _PRIME_1 * ple_index
    return [2 * (_splitmix64((base + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(ngram_size)]


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    return all(n % p for p in range(3, math.isqrt(n) + 1, 2))


def nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


class NGramEmbedding(nn.Module):
    def __init__(self, c: AlbaConfig, ple_index: int = 0):
        super().__init__()
        if c.eos_token_id is None:
            raise ValueError("PLE needs eos_token_id")
        self.ngram_size, self.per = c.ngram_size, c.heads_per_ngram
        self.n_heads = c.ngram_heads
        self.context_len = c.ngram_size - 1
        self.eos = int(c.eos_token_id)
        sizes, offs, tot = [], [], 0
        for h in range(self.n_heads):
            s = nth_prime_after(c.ngram_vocab_size_base - 1, ple_index * self.n_heads + h + 1)
            sizes.append(s)
            offs.append(tot)
            tot += s
        self.register_buffer("layer_multipliers", torch.tensor(
            build_layer_multipliers(c.vocab_size, c.ngram_size, ple_index, c.seed), dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(sizes, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.tensor(offs, dtype=torch.long))
        div = c.make_ngram_vocab_size_divisible_by
        self.ngram_embedding = nn.Embedding(math.ceil(tot / div) * div, c.ple_embed_dim // self.n_heads)

    def _shift(self, ids: torch.Tensor, shift: int, seg_start: torch.Tensor) -> torch.Tensor:
        if shift == 0:
            return ids
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)
        src = pos - shift
        shifted = ids.gather(1, src.clamp_min(0)[None].expand(B, -1))
        valid = ((pos[None] - seg_start) >= shift) & (src[None] >= 0)
        return torch.where(valid, shifted, ids.new_full((), self.eos))

    def hash_ids(self, ids: torch.Tensor, ctx: torch.Tensor | None = None,
                 seq_idx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """ids [B, T] -> row indices [B, T, n_heads]; ctx = the previous context_len ids (EOS if none)."""
        ids = ids.long()
        B, T = ids.shape
        if ctx is None:
            ctx = ids.new_full((B, self.context_len), self.eos)
        hist = torch.cat([ctx, ids], dim=1)
        L = hist.shape[1]
        pos = torch.arange(L, device=ids.device)
        eos_pos = torch.where(hist == self.eos, pos, -1)
        prev = torch.cat([eos_pos.new_full((B, 1), -1), torch.cummax(eos_pos, 1).values[:, :-1]], dim=1)
        seg_start = prev + 1
        if seq_idx is not None:
            sh = torch.cat([seq_idx[:, :1].expand(-1, self.context_len), seq_idx], dim=1)
            is_start = F.pad(sh[:, 1:] != sh[:, :-1], (1, 0), value=False)
            packed = torch.cummax(torch.where(is_start, pos, 0), 1).values
            seg_start = torch.maximum(seg_start, packed)
        sh_ids = [self._shift(hist, s, seg_start) for s in range(self.ngram_size)]
        blocks = []
        for n in range(2, self.ngram_size + 1):
            a = (n - 2) * self.per
            mixed = sh_ids[0] * self.layer_multipliers[0]
            for p in range(1, n):
                mixed = torch.bitwise_xor(mixed, sh_ids[p] * self.layer_multipliers[p])
            sizes = self.ngram_heads_vocab_sizes[a: a + self.per]
            offs = self.ngram_heads_offsets[a: a + self.per]
            blocks.append(torch.remainder(mixed[..., None], sizes.view(1, 1, -1)) + offs.view(1, 1, -1))
        return torch.cat(blocks, -1)[:, -T:], hist[:, -self.context_len:]

    def forward(self, ids, ctx=None, seq_idx=None):
        rows, new_ctx = self.hash_ids(ids, ctx, seq_idx)
        return self.ngram_embedding(rows).flatten(-2), new_ctx


class PLELayer(nn.Module):
    def __init__(self, c: AlbaConfig, ple_index: int = 0):
        super().__init__()
        d, n = c.hidden_size, c.hc_count
        D = d * n
        self.d, self.n = d, n
        self.ple_embedding = NGramEmbedding(c, ple_index)
        self.key_proj = nn.Linear(c.ple_embed_dim, D, bias=False)
        self.value_proj = nn.Linear(c.ple_embed_dim, d, bias=False)
        self.norm_key = RMSNorm(D, group_size=d, eps=c.rms_norm_eps)
        self.norm_query = RMSNorm(D, group_size=d, eps=c.rms_norm_eps)
        self.norm_conv = RMSNorm(D, group_size=d, eps=c.rms_norm_eps)
        self.dilation = c.ngram_size
        self.conv1d = nn.Conv1d(D, D, c.ple_conv_kernel_size, groups=D, dilation=self.dilation, bias=False)

    def forward(self, H: torch.Tensor, ids: torch.Tensor, state: dict | None = None,
                seq_idx: torch.Tensor | None = None) -> torch.Tensor:
        e, new_ctx = self.ple_embedding(ids, None if state is None else state.get("ple_ctx"), seq_idx)
        key = self.norm_key(self.key_proj(e)).unflatten(-1, (self.n, self.d))
        value = self.value_proj(e)
        query = self.norm_query(H).unflatten(-1, (self.n, self.d))
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(self.d)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)
        normed = self.norm_conv(gated.flatten(-2))
        gated = gated.flatten(-2)
        y, conv_state = causal_conv(normed.transpose(1, 2), self.conv1d.weight.squeeze(1), self.dilation, "silu",
                                    None if state is None else state.get("ple_conv"), seq_idx)
        if state is not None:
            state["ple_ctx"], state["ple_conv"] = new_ctx, conv_state.detach()
        return gated + y.transpose(1, 2)


# ======================================================================================================
# decoder layer, model, MTP
# ======================================================================================================
@dataclass
class ForwardContext:
    """Per-forward information shared by all layers."""
    ids: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor
    seq_idx: torch.Tensor | None = None
    attn_mode: str = "sparse"          # "sparse" = the exported QSA semantics; "dense" = plain causal attention
    collect_kl: bool = False
    kl_selected_only: bool = False


class DecoderLayer(nn.Module):
    def __init__(self, c: AlbaConfig, layer_idx: int, ple_index: int | None):
        super().__init__()
        self.layer_type = c.layer_type(layer_idx)
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(c)
        else:
            self.self_attn = Attention(c)
        self.mlp = SparseMoeBlock(c)
        self.ple = PLELayer(c, ple_index) if ple_index is not None else None
        self.attn_hyper_connection = GatedResidual(c)
        self.mlp_hyper_connection = GatedResidual(c)

    def forward(self, H: torch.Tensor, ctx: ForwardContext, state: dict | None = None, use_ple: bool = True):
        if self.ple is not None and use_ple:
            H = H + self.ple(H, ctx.ids, state, ctx.seq_idx)
        x, inj = self.attn_hyper_connection(H)
        kl = None
        if self.layer_type == "linear_attention":
            y = self.linear_attn(x, state, ctx.seq_idx)
        else:
            y, kl = self.self_attn(x, ctx, state)
        H = GatedResidual.combine(H, y, inj)
        x, inj = self.mlp_hyper_connection(H)
        y, router_logits = self.mlp(x)
        H = GatedResidual.combine(H, y, inj)
        return H, router_logits, kl


class AlbaCache:
    """Inference state: one slot per logical layer (loop r, physical layer i) -> index r * U + i."""

    def __init__(self, num_logical_layers: int):
        self.slots: list[dict[str, Any]] = [dict() for _ in range(num_logical_layers)]
        self.seen = 0


@dataclass
class RouterStats:
    """Accumulates HF `load_balancing_loss_func` terms over all logical layers."""
    tokens_per_expert: torch.Tensor | None = None
    prob_sum: torch.Tensor | None = None
    rows: int = 0
    per_layer_load: list[torch.Tensor] = field(default_factory=list)

    def add(self, logits: torch.Tensor, top_k: int, num_experts: int) -> None:
        probs = logits.float().softmax(-1)
        sel = probs.topk(top_k, dim=-1).indices
        cnt = torch.zeros(num_experts, device=logits.device).scatter_add_(
            0, sel.reshape(-1), torch.ones(sel.numel(), device=logits.device))
        self.tokens_per_expert = cnt if self.tokens_per_expert is None else self.tokens_per_expert + cnt
        ps = probs.sum(0)
        self.prob_sum = ps if self.prob_sum is None else self.prob_sum + ps
        self.rows += probs.shape[0]
        self.per_layer_load.append((cnt / cnt.sum()).detach())

    def loss(self, num_experts: int) -> torch.Tensor:
        return num_experts * ((self.tokens_per_expert / self.rows) * (self.prob_sum / self.rows)).sum()


class AlbaModel(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size, c.pad_token_id)
        self.layers = nn.ModuleList([
            DecoderLayer(c, i, c.ple_layer_ids.index(i + 1) if (i + 1) in c.ple_layer_ids else None)
            for i in range(c.num_unique_layers)])
        self.hyper_connection_mixer = GatedResidual(c, use_combine=False)   # acts as the final norm
        self.gradient_checkpointing = False

    def positions(self, B: int, T: int, offset: int, seq_idx: torch.Tensor | None, device) -> torch.Tensor:
        if seq_idx is None:
            return (torch.arange(offset, offset + T, device=device))[None].expand(B, -1)
        idx = torch.arange(T, device=device)[None].expand(B, -1)
        start = F.pad(seq_idx[:, 1:] != seq_idx[:, :-1], (1, 0), value=True)
        first = torch.cummax(torch.where(start, idx, 0), 1).values
        return idx - first

    def forward(self, input_ids: torch.Tensor, cache: AlbaCache | None = None, seq_idx: torch.Tensor | None = None,
                num_loops: int | None = None, attn_mode: str = "sparse", collect_kl: bool = False,
                kl_selected_only: bool = False) -> dict[str, Any]:
        c = self.config
        R = c.num_loops if num_loops is None else num_loops
        B, T = input_ids.shape
        offset = 0 if cache is None else cache.seen
        if cache is not None and seq_idx is not None:
            raise ValueError("seq_idx is for packed training batches, not cached inference")
        pos = self.positions(B, T, 0, seq_idx, input_ids.device) if seq_idx is not None else \
            self.positions(B, offset + T, 0, None, input_ids.device)        # full table: the indexer pools past blocks
        cos, sin = rope_tables(pos, c.rotary_dim, c.rope_theta)
        ctx = ForwardContext(input_ids, cos, sin, seq_idx, attn_mode, collect_kl, kl_selected_only)
        H = self.embed_tokens(input_ids).repeat(1, 1, c.hc_count)
        stats, kls = RouterStats(), []
        U = len(self.layers)
        for r in range(R):
            for i, layer in enumerate(self.layers):
                state = None if cache is None else cache.slots[r * U + i]
                use_ple = (r == 0) or not c.ple_first_loop_only
                if self.gradient_checkpointing and self.training and state is None:
                    H, logits, kl = checkpoint(layer, H, ctx, None, use_ple, use_reentrant=False)
                else:
                    H, logits, kl = layer(H, ctx, state, use_ple)
                stats.add(logits, c.num_experts_per_tok, c.num_experts)
                if kl is not None:
                    kls.append(kl)
        if cache is not None:
            cache.seen += T
        return {"hidden_hc": H, "last_hidden_state": self.hyper_connection_mixer(H), "router_stats": stats,
                "indexer_kl": kls, "ctx": ctx}


class MTPBlock(nn.Module):
    """One QSA + MoE block fed by [enorm(emb(x_{t+1})) ; hnorm(h_t)] per hc stream (llama.cpp graph_mtp)."""

    def __init__(self, c: AlbaConfig):
        super().__init__()
        d, n = c.hidden_size, c.hc_count
        self.n, self.d = n, d
        self.enorm = RMSNorm(d, eps=c.rms_norm_eps)
        self.hnorm = RMSNorm(n * d, eps=c.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * d, d, bias=False)
        attn_idx = c.full_attention_interval - 1                      # an indexed_attention layer id
        self.layer = DecoderLayer(c, attn_idx, None)
        self.hyper_connection_mixer = GatedResidual(c, use_combine=False)

    def forward(self, H: torch.Tensor, emb_next: torch.Tensor, ctx: ForwardContext):
        B, T, _ = H.shape
        h = self.hnorm(H).unflatten(-1, (self.n, self.d))
        e = self.enorm(emb_next).unsqueeze(-2).expand(B, T, self.n, self.d)
        Hm = self.eh_proj(torch.cat([e, h], -1)).flatten(-2)
        Hm, logits, kl = self.layer(Hm, ctx, None, use_ple=False)
        return self.hyper_connection_mixer(Hm), logits, kl


def _ce_chunk(h: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(F.linear(h, w).float(), y, ignore_index=-100, reduction="sum")


def chunked_cross_entropy(h: torch.Tensor, w: torch.Tensor, labels: torch.Tensor, chunk: int = 4096,
                          use_checkpoint: bool = True) -> torch.Tensor:
    """Mean CE of F.linear(h, w) against labels without keeping all logits alive in the backward."""
    h, labels = h.reshape(-1, h.shape[-1]), labels.reshape(-1)
    n = (labels != -100).sum().clamp_min(1)
    total = h.new_zeros((), dtype=torch.float32)
    for s in range(0, h.shape[0], chunk):
        hc, yc = h[s: s + chunk], labels[s: s + chunk]
        if use_checkpoint and torch.is_grad_enabled():
            total = total + checkpoint(_ce_chunk, hc, w, yc, use_reentrant=False)
        else:
            total = total + _ce_chunk(hc, w, yc)
    return total / n


class AlbaForCausalLM(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.config = c
        self.model = AlbaModel(c)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        if c.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.mtp = MTPBlock(c) if c.num_mtp_layers > 0 else None
        self.apply(self._init_weights)

    # -- initialisation: Qwen4MoePreTrainedModel._init_weights ------------------------------------------
    def _init_weights(self, m: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, std)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()
        if isinstance(m, RMSNorm):
            nn.init.zeros_(m.weight)
        elif isinstance(m, RMSNormGated):
            nn.init.ones_(m.weight)
        elif isinstance(m, GatedDeltaNet):
            nn.init.ones_(m.dt_bias)
            with torch.no_grad():
                m.A_log.copy_(torch.empty_like(m.A_log).uniform_(0.01, 16).log_())
        elif isinstance(m, Experts):
            nn.init.normal_(m.gate_up_proj, 0.0, std)
            nn.init.normal_(m.down_proj, 0.0, std)
        elif isinstance(m, TopKRouter):
            nn.init.normal_(m.weight, 0.0, std)
        elif isinstance(m, PLELayer):
            nn.init.zeros_(m.conv1d.weight)

    # -- utilities ---------------------------------------------------------------------------------------
    def set_gdn_recurrent(self, flag: bool) -> None:
        for m in self.modules():
            if isinstance(m, GatedDeltaNet):
                m.force_recurrent = flag

    def set_gdn_backend(self, name: str) -> None:
        if name not in GDN_BACKENDS:
            raise ValueError(f"gdn backend must be one of {GDN_BACKENDS}")
        for m in self.modules():
            if isinstance(m, GatedDeltaNet):
                m.backend = name

    def set_grouped_mm(self, flag: bool) -> None:
        for m in self.modules():
            if isinstance(m, Experts):
                m.use_grouped_mm = flag

    def new_cache(self, num_loops: int | None = None) -> AlbaCache:
        R = self.config.num_loops if num_loops is None else num_loops
        return AlbaCache(R * self.config.num_unique_layers)

    # -- forward -----------------------------------------------------------------------------------------
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, cache: AlbaCache | None = None,
                seq_idx: torch.Tensor | None = None, num_loops: int | None = None, attn_mode: str = "sparse",
                collect_kl: bool = False, kl_selected_only: bool = False, return_logits: bool | None = None,
                use_mtp: bool = True) -> dict[str, Any]:
        c = self.config
        out = self.model(input_ids, cache, seq_idx, num_loops, attn_mode, collect_kl, kl_selected_only)
        h = out["last_hidden_state"]
        res: dict[str, Any] = {"router_stats": out["router_stats"]}
        if return_logits or (return_logits is None and labels is None):
            res["logits"] = self.lm_head(h)
        if labels is None:
            if out["indexer_kl"]:
                res["indexer_kl"] = torch.stack(out["indexer_kl"]).mean()
            return res
        lm_loss = chunked_cross_entropy(h[:, :-1], self.lm_head.weight, labels[:, 1:])
        aux = out["router_stats"].loss(c.num_experts)
        total = lm_loss + c.router_aux_loss_coef * aux
        res.update(lm_loss=lm_loss, aux_loss=aux)
        kls = list(out["indexer_kl"])
        T = input_ids.shape[1]
        if self.mtp is not None and use_mtp and T > 2:
            ctx = out["ctx"]
            mctx = ForwardContext(None, ctx.cos[:, : T - 1], ctx.sin[:, : T - 1],
                                  None if seq_idx is None else seq_idx[:, :-1], attn_mode, collect_kl,
                                  kl_selected_only)
            emb_next = self.model.embed_tokens(input_ids[:, 1:])
            hm, mlogits, mkl = self.mtp(out["hidden_hc"][:, :-1], emb_next, mctx)
            if mkl is not None:
                kls.append(mkl)
            mtp_labels = labels[:, 2:]
            if seq_idx is not None:                         # do not predict across a document boundary
                cross = seq_idx[:, 2:] != seq_idx[:, :-2]
                mtp_labels = mtp_labels.masked_fill(cross, -100)
            mtp_loss = chunked_cross_entropy(hm[:, :-1], self.lm_head.weight, mtp_labels)
            total = total + c.mtp_loss_weight * mtp_loss
            res["mtp_loss"] = mtp_loss
        if kls:
            res["indexer_kl"] = torch.stack(kls).mean()
            total = total + res["indexer_kl"]
        res["loss"] = total
        return res


# ======================================================================================================
# export helper: loop -> independent layers
# ======================================================================================================
def unrolled_state_dict(model: AlbaForCausalLM, include_mtp: bool = False) -> dict[str, torch.Tensor]:
    """HF runtime state dict of the unrolled model: logical layer r * U + i = copy of physical layer i.
    PLE parameters exist only in loop 0 (the single PLE layer llama.cpp supports)."""
    c = model.config
    U = c.num_unique_layers
    sd = model.state_dict()
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("mtp.") and not include_mtp:
            continue
        if k.startswith("model.layers."):
            parts = k.split(".")
            i = int(parts[2])
            rest = ".".join(parts[3:])
            for r in range(c.num_loops):
                if rest.startswith("ple.") and r > 0:
                    continue
                out[f"model.layers.{r * U + i}.{rest}"] = v.detach().clone()
        else:
            out[k] = v.detach().clone()
    if c.tie_word_embeddings:
        out["lm_head.weight"] = out["model.embed_tokens.weight"]
    return out


def unroll(model: AlbaForCausalLM) -> AlbaForCausalLM:
    """An AlbaForCausalLM with num_loops*U physical layers and one loop: must give identical logits."""
    c = model.config
    uc = c.replace(num_unique_layers=c.num_unique_layers * c.num_loops, num_loops=1)
    um = AlbaForCausalLM(uc).to(next(model.parameters()).device)
    sd = unrolled_state_dict(model, include_mtp=True)
    missing, unexpected = um.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.startswith("lm_head")]
    if missing or unexpected:
        raise RuntimeError(f"unroll mismatch: missing={missing} unexpected={unexpected}")
    return um


def param_report(model: AlbaForCausalLM) -> dict[str, Any]:
    """Unique parameters by component (same buckets as reference/param_budget.py)."""
    c = model.config
    seen: set[int] = set()
    buckets: dict[str, int] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        if id(p) in seen:
            continue
        seen.add(id(p))
        if name.startswith("mtp."):
            b = "mtp"
        elif "embed_tokens" in name or name.startswith("lm_head"):
            b = "embedding (tied)"
        elif ".ple." in name:
            b = "ple_table" if "ngram_embedding" in name else "ple_proj"
        elif "hyper_connection" in name:
            b = "hyper_connections"
        elif ".linear_attn." in name:
            b = "gdn"
        elif ".self_attn.indexer." in name:
            b = "qsa_indexer"
        elif ".self_attn." in name:
            b = "qsa_attention"
        elif ".mlp.experts." in name:
            b = "moe_routed_experts"
        elif ".mlp." in name:
            b = "moe_shared_router"
        else:
            b = "other"
        buckets[b] = buckets.get(b, 0) + p.numel()
    inference = sum(v for k, v in buckets.items() if k != "mtp")
    return {"buckets": buckets, "inference_total": inference, "mtp": buckets.get("mtp", 0),
            "num_loops": c.num_loops}
