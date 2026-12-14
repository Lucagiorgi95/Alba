"""
Alba reference implementation (CPU-friendly PyTorch).

The dataclass defaults ARE the Alba-150M config (149.99M inference parameters); the single
source of truth for the real project is configs/alba-150m.yaml, loadable with load_config().

A small Qwen4-architecture language model -- Gated DeltaNet + Qwen Sparse Attention (QSA)
in a 3:1 pattern, sparse MoE with a gated shared expert, PLE n-gram hash embeddings,
4-stream hyper-connections (gated residual), one MTP block -- plus weight-tied loops:
the same physical stack of layers is applied `num_loops` times.

Semantics follow the official implementations read on 2026-12-14:
  * transformers  src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
  * llama.cpp     src/models/qwen4exp.cpp (+ conversion/qwen4exp.py)
Tensor names mirror the HF ones so an exporter can map them 1:1.

This file is a *reference for validation and budgeting*, not the training code:
it uses pure-PyTorch kernels (chunked delta rule, dense-masked QSA) so it runs anywhere.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- config
@dataclass
class AlbaConfig:
    vocab_size: int = 32768
    hidden_size: int = 640
    num_unique_layers: int = 8          # physical layers in the looped core
    num_loops: int = 3                  # R: how many times the core is applied
    full_attention_interval: int = 4    # 3 GDN + 1 QSA
    layer_pattern: str = ""             # optional override, e.g. "GGGA" or "G"*33+"A"
    # QSA layers (gated attention + indexer)
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 128
    partial_rotary_factor: float = 0.5  # 64 rotary dims
    rope_theta: float = 1.0e7
    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_budget: int = 2048          # tokens selected from complete blocks
    indexer_compress_ratio: int = 4     # block size
    # Gated DeltaNet layers
    linear_num_key_heads: int = 10
    linear_num_value_heads: int = 20
    linear_key_head_dim: int = 64
    linear_value_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    gdn_chunk_size: int = 64
    # MoE
    num_experts: int = 16
    num_experts_per_tok: int = 4
    moe_intermediate_size: int = 288
    shared_expert_intermediate_size: int = 288
    router_aux_loss_coef: float = 1e-3
    dense_ffn: int = 0                  # >0 replaces MoE with a dense SwiGLU (ablation only)
    # hyper-connections
    hc_count: int = 4
    hc_lowrank: int = 80
    # PLE n-gram embedding (1-based layer ids, applied in the first loop only)
    ple_layer_ids: tuple = (2,)
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 33000
    make_ngram_vocab_size_divisible_by: int = 128
    ple_conv_kernel_size: int = 4
    seed: int = 1234
    eos_token_id: int = 0
    # MTP
    num_mtp_layers: int = 1
    mtp_loss_weight: float = 0.3
    # misc
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    def layer_kind(self, i: int) -> str:
        """'G' = Gated DeltaNet, 'A' = QSA attention, for physical layer i."""
        if self.layer_pattern:
            return self.layer_pattern[i % len(self.layer_pattern)]
        return "A" if (i + 1) % self.full_attention_interval == 0 else "G"

    def to_dict(self):
        return asdict(self)


def load_config(path: str | os.PathLike, **overrides) -> "AlbaConfig":
    """Build an AlbaConfig from configs/alba-150m.yaml (sections `model` and `loop`, needs PyYAML).
    Keys that the reference does not model (e.g. mrope_section, output_gate_type) are ignored."""
    import yaml
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    names = {fl.name for fl in dataclasses.fields(AlbaConfig)}
    kw = {}
    for section in ("model", "loop"):
        for k, v in (raw.get(section) or {}).items():
            if k in names and v is not None:
                kw[k] = tuple(v) if isinstance(v, list) else v
    kw.update(overrides)
    return AlbaConfig(**kw)


# ----------------------------------------------------------------------------- norms
class RMSNorm(nn.Module):
    """Zero-centred RMSNorm (weight stored as w, applied as 1 + w), optional per-group."""

    def __init__(self, dim: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.group_size = group_size
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        if self.group_size is not None:
            xf = xf.reshape(*xf.shape[:-1], -1, self.group_size)
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            y = y.flatten(-2)
        return (y * (1.0 + self.weight.float())).type_as(x)


class RMSNormGated(nn.Module):
    """norm(x) * act(gate); Qwen4 uses a sigmoid output gate in Gated DeltaNet."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x, gate):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * xf * torch.sigmoid(gate.float())).type_as(x)


# ----------------------------------------------------------------------------- rope
def rope_cos_sin(T: int, rot_dim: int, theta: float, device=None):
    inv = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32) / rot_dim))
    ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    emb = torch.cat([ang, ang], dim=-1)            # [T, rot_dim]
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_partial_rope(x, cos, sin):
    """x: [..., T, D]; rotates the first cos.shape[-1] dims (neox / rotate-half convention)."""
    r = cos.shape[-1]
    xr, xp = x[..., :r], x[..., r:]
    xr = xr * cos + rotate_half(xr) * sin
    return torch.cat([xr, xp], dim=-1)


# ----------------------------------------------------------------------------- gated delta rule
def l2norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def gated_delta_rule_recurrent(q, k, v, g, beta, state=None):
    """Token-by-token reference. q,k:[B,T,H,Dk] v:[B,T,H,Dv] g,beta:[B,T,H]."""
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    q = q.float() * Dk ** -0.5
    k, v, g, beta = k.float(), v.float(), g.float(), beta.float()
    S = torch.zeros(B, H, Dk, Dv) if state is None else state.float()
    out = torch.empty(B, T, H, Dv)
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        kv_mem = torch.einsum("bhk,bhkv->bhv", k[:, t], S)
        delta = (v[:, t] - kv_mem) * beta[:, t][..., None]
        S = S + torch.einsum("bhk,bhv->bhkv", k[:, t], delta)
        out[:, t] = torch.einsum("bhk,bhkv->bhv", q[:, t], S)
    return out, S


def gated_delta_rule_chunked(q, k, v, g, beta, chunk_size=64, state=None):
    """Chunk-parallel (WY) form, same maths as the recurrent one."""
    B, T, H, Dk = k.shape
    Dv = v.shape[-1]
    q, k, v, beta, g = [x.transpose(1, 2).contiguous().float() for x in (q, k, v, beta, g)]
    pad = (chunk_size - T % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    Tp = T + pad
    N = Tp // chunk_size
    q = q * Dk ** -0.5
    v_beta = v * beta[..., None]
    k_beta = k * beta[..., None]
    q, k, v, k_beta, v_beta = (x.reshape(B, H, N, chunk_size, x.shape[-1]) for x in (q, k, v, k_beta, v_beta))
    g = g.reshape(B, H, N, chunk_size).cumsum(-1)
    incl = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=0)
    decay = (g[..., :, None] - g[..., None, :]).tril().exp().tril()
    A = -((k_beta @ k.transpose(-1, -2)) * decay).masked_fill(incl, 0)
    for i in range(1, chunk_size):                       # forward substitution: (I + A)^-1
        row = A[..., i, :i].clone()
        sub = A[..., :i, :i].clone()
        A[..., i, :i] = row + (row[..., None] * sub).sum(-2)
    A = A + torch.eye(chunk_size)
    u = A @ v_beta
    w = A @ (k_beta * g.exp()[..., None])
    S = torch.zeros(B, H, Dk, Dv) if state is None else state.float()
    out = torch.zeros_like(u)
    strict = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=1)
    for n in range(N):
        qi, ki = q[:, :, n], k[:, :, n]
        attn = (qi @ ki.transpose(-1, -2) * decay[:, :, n]).masked_fill(strict, 0)
        v_new = u[:, :, n] - w[:, :, n] @ S
        out[:, :, n] = (qi * g[:, :, n, :, None].exp()) @ S + attn @ v_new
        S = S * g[:, :, n, -1, None, None].exp() + \
            (ki * (g[:, :, n, -1, None] - g[:, :, n]).exp()[..., None]).transpose(-1, -2) @ v_new
    out = out.reshape(B, H, Tp, Dv)[:, :, :T].transpose(1, 2)
    return out, S


# ----------------------------------------------------------------------------- Gated DeltaNet
class GatedDeltaNet(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        d = c.hidden_size
        self.hk, self.hv = c.linear_num_key_heads, c.linear_num_value_heads
        self.dk, self.dv = c.linear_key_head_dim, c.linear_value_head_dim
        self.key_dim, self.value_dim = self.hk * self.dk, self.hv * self.dv
        self.chunk = c.gdn_chunk_size
        conv_dim = 2 * self.key_dim + self.value_dim
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, c.linear_conv_kernel_dim, groups=conv_dim,
                                bias=False, padding=c.linear_conv_kernel_dim - 1)
        self.dt_bias = nn.Parameter(torch.ones(self.hv))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.hv).uniform_(0.01, 16)))
        self.norm = RMSNormGated(self.dv, eps=c.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, d, bias=False)
        self.in_proj_qkv = nn.Linear(d, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(d, self.hv, bias=False)
        self.in_proj_a = nn.Linear(d, self.hv, bias=False)
        self.mode = "chunk"

    def forward(self, x, **_):
        B, T, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        qkv = F.silu(self.conv1d(qkv)[..., :T]).transpose(1, 2)
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], -1)
        q = l2norm(q.reshape(B, T, self.hk, self.dk).float())
        k = l2norm(k.reshape(B, T, self.hk, self.dk).float())
        v = v.reshape(B, T, self.hv, self.dv)
        rep = self.hv // self.hk
        if rep > 1:
            q, k = q.repeat_interleave(rep, 2), k.repeat_interleave(rep, 2)
        beta = torch.sigmoid(self.in_proj_b(x))
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        if self.mode == "chunk":
            o, _ = gated_delta_rule_chunked(q, k, v, g, beta, self.chunk)
        else:
            o, _ = gated_delta_rule_recurrent(q, k, v, g, beta)
        z = self.in_proj_z(x).reshape(B, T, self.hv, self.dv)
        o = self.norm(o.to(x.dtype), z)
        return self.out_proj(o.reshape(B, T, self.value_dim)), None


# ----------------------------------------------------------------------------- QSA
class QSAIndexer(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.h, self.dim = c.indexer_n_heads, c.indexer_head_dim
        self.budget, self.r = c.indexer_budget, c.indexer_compress_ratio
        self.index_qk_proj = nn.Linear(c.hidden_size, (self.h + 1) * self.dim, bias=False)
        self.q_layernorm = RMSNorm(self.dim, eps=c.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.dim, eps=c.rms_norm_eps)

    def scores(self, x, cos, sin):
        """Block scores [B, T, G]; -inf where the block is not complete-and-visible."""
        B, T, _ = x.shape
        r = self.r
        q, k = torch.split(self.index_qk_proj(x), [self.h * self.dim, self.dim], -1)
        q = self.q_layernorm(q.reshape(B, T, self.h, self.dim))
        q = apply_partial_rope(q.transpose(1, 2), cos, sin).transpose(1, 2)      # [B,T,h,dim]
        G = T // r                                                               # complete blocks only
        if G == 0:
            return None
        kb = k[:, : G * r].reshape(B, G, r, self.dim).float().mean(2)            # pool before norm/rope
        kb = self.k_layernorm(kb)
        cos_b, sin_b = cos[0: G * r: r], sin[0: G * r: r]                        # rope at block start
        kb = apply_partial_rope(kb, cos_b, sin_b)
        s = torch.einsum("bthd,bgd->bthg", q.float(), kb.float()).relu().sum(2) / math.sqrt(self.dim)
        t_idx = torch.arange(T)[:, None]
        g_idx = torch.arange(G)[None, :]
        visible = g_idx < ((t_idx + 1) // r)                                     # complete & causal
        return s.masked_fill(~visible, float("-inf"))

    def token_mask(self, s, T):
        """Boolean [B,T,T]: selected complete blocks (top budget/r) + the query's tail."""
        r = self.r
        t_idx = torch.arange(T)[:, None]
        j_idx = torch.arange(T)[None, :]
        complete = ((t_idx + 1) // r) * r
        tail = (j_idx >= complete) & (j_idx <= t_idx)                             # [T,T]
        if s is None:
            return tail.expand(1, T, T)
        B, _, G = s.shape
        kb = self.budget // r
        if G <= kb:                                                               # everything selected
            sel_g = torch.isfinite(s)
        else:
            top = s.topk(kb, dim=-1).indices
            sel_g = torch.zeros_like(s, dtype=torch.bool).scatter_(-1, top, True) & torch.isfinite(s)
        sel_tok = torch.zeros(B, T, T, dtype=torch.bool)
        sel_tok[..., : G * r] = sel_g.repeat_interleave(r, dim=-1)
        return sel_tok | tail


class Attention(nn.Module):
    """Gated GQA softmax attention over the tokens chosen by the QSA indexer."""

    def __init__(self, c: AlbaConfig):
        super().__init__()
        d = c.hidden_size
        self.h, self.hkv, self.hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.q_proj = nn.Linear(d, self.h * self.hd * 2, bias=False)   # [q | gate] per head
        self.k_proj = nn.Linear(d, self.hkv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, self.hkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.h * self.hd, d, bias=False)
        self.q_norm = RMSNorm(self.hd, eps=c.rms_norm_eps)
        self.k_norm = RMSNorm(self.hd, eps=c.rms_norm_eps)
        self.indexer = QSAIndexer(c)
        self.force_dense = False
        self.collect_indexer_kl = False

    def forward(self, x, cos=None, sin=None, **_):
        B, T, _ = x.shape
        qg = self.q_proj(x).view(B, T, self.h, 2 * self.hd)
        q, gate = qg[..., : self.hd], qg[..., self.hd:]
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.hkv, self.hd)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.hkv, self.hd).transpose(1, 2)
        q, k = apply_partial_rope(q, cos, sin), apply_partial_rope(k, cos, sin)
        rep = self.h // self.hkv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        s_idx = None
        if self.force_dense:
            allowed = causal.expand(B, T, T)
        else:
            s_idx = self.indexer.scores(x.detach(), cos, sin)        # indexer never gets LM gradient
            allowed = self.indexer.token_mask(s_idx, T).expand(B, T, T)
        att = (q @ k.transpose(-1, -2)) * self.hd ** -0.5
        att = att.float().masked_fill(~allowed[:, None], float("-inf"))
        p = att.softmax(-1)
        o = (p.to(v.dtype) @ v).transpose(1, 2).reshape(B, T, self.h * self.hd)
        o = o * torch.sigmoid(gate.reshape(B, T, -1))
        aux = None
        if self.collect_indexer_kl and s_idx is not None:
            aux = self._indexer_kl(p.detach(), s_idx, T)
        return self.o_proj(o), aux

    def _indexer_kl(self, p, s, T):
        """KL(teacher || indexer): teacher = head-mean attention, max-pooled per block (Qwen3.8 recipe)."""
        r = self.indexer.r
        G = s.shape[-1]
        tp = p.mean(1)[..., : G * r].reshape(p.shape[0], T, G, r).amax(-1)      # [B,T,G]
        valid = torch.isfinite(s)
        tp = tp.masked_fill(~valid, 0)
        rows = valid.any(-1)
        tp = tp / tp.sum(-1, keepdim=True).clamp_min(1e-9)
        logq = s.masked_fill(~valid, -1e9).log_softmax(-1)
        kl = (tp * (tp.clamp_min(1e-9).log() - logq)).sum(-1)
        return kl[rows].mean() if rows.any() else s.new_zeros(())


# ----------------------------------------------------------------------------- MoE
class MLP(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoe(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        d, E, f = c.hidden_size, c.num_experts, c.moe_intermediate_size
        self.E, self.k = E, c.num_experts_per_tok
        self.gate_weight = nn.Parameter(torch.zeros(E, d))                 # router (HF: mlp.gate.weight)
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * f, d) * c.initializer_range)
        self.down_proj = nn.Parameter(torch.randn(E, d, f) * c.initializer_range)
        self.shared_expert = MLP(d, c.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(d, 1, bias=False)
        self.last_load = None

    def forward(self, x):
        B, T, d = x.shape
        xf = x.reshape(-1, d)
        logits = F.linear(xf, self.gate_weight).float()
        probs = logits.softmax(-1)
        topv, topi = probs.topk(self.k, -1)
        topv = topv / topv.sum(-1, keepdim=True)
        out = torch.zeros_like(xf)
        for e in range(self.E):
            tok, slot = torch.where(topi == e)
            if tok.numel() == 0:
                continue
            gu = F.linear(xf[tok], self.gate_up_proj[e])
            gte, up = gu.chunk(2, -1)
            y = F.linear(F.silu(gte) * up, self.down_proj[e]) * topv[tok, slot, None].to(xf.dtype)
            out.index_add_(0, tok, y)
        out = out + torch.sigmoid(self.shared_expert_gate(xf)) * self.shared_expert(xf)
        load = torch.bincount(topi.reshape(-1), minlength=self.E).float() / topi.numel()
        self.last_load = load.detach()
        aux = self.E * (load * probs.mean(0)).sum()                       # switch-style balance loss
        return out.view(B, T, d), aux


class DenseFFN(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.mlp = MLP(c.hidden_size, c.dense_ffn)

    def forward(self, x):
        return self.mlp(x), x.new_zeros(())


# ----------------------------------------------------------------------------- hyper-connections
class GatedResidual(nn.Module):
    """Qwen4 gated residual over hc_count streams (llama.cpp: hc_*_norm/down/up/inject)."""

    def __init__(self, c: AlbaConfig, use_combine=True):
        super().__init__()
        self.n, self.d = c.hc_count, c.hidden_size
        D = self.n * self.d
        self.hc_norm = RMSNorm(D, group_size=self.d, eps=c.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(D, c.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(c.hc_lowrank, D, bias=False)
        self.block_inject_weight = nn.Linear(D, self.n, bias=False) if use_combine else None

    def forward(self, H):
        Hn = self.hc_norm(H)
        w = F.silu(self.input_mix_weight_down(Hn) / self.n)
        w = torch.sigmoid(self.input_mix_weight_up(w)).unflatten(-1, (self.n, self.d))
        mixed = (w * Hn.unflatten(-1, (self.n, self.d))).mean(-2)
        if self.block_inject_weight is None:
            return mixed
        inj = 2 * torch.sigmoid(self.block_inject_weight(Hn) / self.n)
        return mixed, inj

    @staticmethod
    def combine(H, y, inj):
        return H + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


# ----------------------------------------------------------------------------- PLE n-gram embedding
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(v):
    v = (v + _SPLITMIX_GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _SPLITMIX_M1) & _MASK64
    v = ((v ^ (v >> 27)) * _SPLITMIX_M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def build_layer_multipliers(vocab, ngram_size, ple_index, seed):
    max_long = (1 << 63) - 1
    half = max(1, (max_long // max(vocab, 1)) // 2)
    base = seed + _PRIME_1 * ple_index
    return [2 * (_splitmix64((base + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(ngram_size)]


def _is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    return all(n % p for p in range(3, math.isqrt(n) + 1, 2))


def _nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


class NGramEmbedding(nn.Module):
    def __init__(self, c: AlbaConfig, ple_index=0):
        super().__init__()
        self.ngram_size, self.per = c.ngram_size, c.heads_per_ngram
        self.n_heads = (c.ngram_size - 1) * c.heads_per_ngram
        self.eos = c.eos_token_id
        self.head_dim = c.hidden_size // self.n_heads
        sizes, offs, tot = [], [], 0
        for h in range(self.n_heads):
            s = _nth_prime_after(c.ngram_vocab_size_base - 1, ple_index * self.n_heads + h + 1)
            sizes.append(s)
            offs.append(tot)
            tot += s
        self.register_buffer("layer_multipliers",
                             torch.tensor(build_layer_multipliers(c.vocab_size, c.ngram_size, ple_index, c.seed)))
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(sizes, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.tensor(offs, dtype=torch.long))
        div = c.make_ngram_vocab_size_divisible_by
        self.ngram_embedding = nn.Embedding(math.ceil(tot / div) * div, self.head_dim)

    def shift_ignore_eos(self, ids, shift):
        if shift == 0:
            return ids
        B, T = ids.shape
        pos = torch.arange(T)
        eos_pos = torch.where(ids == self.eos, pos, -1)
        prev_incl = torch.cummax(eos_pos, dim=1).values
        prev = torch.cat([eos_pos.new_full((B, 1), -1), prev_incl[:, :-1]], dim=1)
        seg_start = prev + 1
        src = pos - shift
        shifted = ids.gather(1, src.clamp_min(0).unsqueeze(0).expand(B, -1))
        valid = ((pos.unsqueeze(0) - seg_start) >= shift) & (src.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, ids.new_full((), self.eos))

    def hash_ids(self, ids):
        ids = ids.long()
        sh = [self.shift_ignore_eos(ids, s) for s in range(self.ngram_size)]
        blocks = []
        for n in range(2, self.ngram_size + 1):
            a = (n - 2) * self.per
            mixed = sh[0] * self.layer_multipliers[0]
            for p in range(1, n):
                mixed = torch.bitwise_xor(mixed, sh[p] * self.layer_multipliers[p])
            sizes = self.ngram_heads_vocab_sizes[a: a + self.per]
            offs = self.ngram_heads_offsets[a: a + self.per]
            blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes.view(1, 1, -1)) + offs.view(1, 1, -1))
        return torch.cat(blocks, -1)                                          # [B,T,n_heads]

    def forward(self, ids):
        return self.ngram_embedding(self.hash_ids(ids)).flatten(-2)           # [B,T,hidden]


class PLELayer(nn.Module):
    def __init__(self, c: AlbaConfig, ple_index=0):
        super().__init__()
        d, n = c.hidden_size, c.hc_count
        D = d * n
        self.d, self.n = d, n
        self.ple_embedding = NGramEmbedding(c, ple_index)
        self.key_proj = nn.Linear(d, D, bias=False)
        self.value_proj = nn.Linear(d, d, bias=False)
        self.norm_key = RMSNorm(D, group_size=d, eps=c.rms_norm_eps)
        self.norm_query = RMSNorm(D, group_size=d, eps=c.rms_norm_eps)
        self.norm_conv = RMSNorm(D, group_size=d, eps=c.rms_norm_eps)
        self.K, self.dil = c.ple_conv_kernel_size, c.ngram_size
        self.conv1d = nn.Conv1d(D, D, self.K, groups=D, dilation=self.dil, bias=False)

    def forward(self, H, ids):
        e = self.ple_embedding(ids)
        key = self.norm_key(self.key_proj(e)).unflatten(-1, (self.n, self.d))
        value = self.value_proj(e)
        query = self.norm_query(H).unflatten(-1, (self.n, self.d))
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(self.d)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        normed = self.norm_conv(gated)
        T = H.shape[1]
        y = F.conv1d(normed.transpose(1, 2), self.conv1d.weight, padding=(self.K - 1) * self.dil,
                     dilation=self.dil, groups=normed.shape[-1])[..., :T]
        return gated + F.silu(y).transpose(1, 2)


# ----------------------------------------------------------------------------- decoder layer
class DecoderLayer(nn.Module):
    def __init__(self, c: AlbaConfig, kind: str, with_ple: bool):
        super().__init__()
        self.kind = kind
        if kind == "G":
            self.linear_attn = GatedDeltaNet(c)
        else:
            self.self_attn = Attention(c)
        self.mlp = SparseMoe(c) if c.dense_ffn == 0 else DenseFFN(c)
        self.ple = PLELayer(c) if with_ple else None
        self.attn_hyper_connection = GatedResidual(c)
        self.mlp_hyper_connection = GatedResidual(c)

    def forward(self, H, ids, cos, sin, use_ple=True):
        idx_kl = None
        if self.ple is not None and use_ple:
            H = H + self.ple(H, ids)
        x, inj = self.attn_hyper_connection(H)
        mixer = self.linear_attn if self.kind == "G" else self.self_attn
        y, idx_kl = mixer(x, cos=cos, sin=sin)
        H = GatedResidual.combine(H, y, inj)
        x, inj = self.mlp_hyper_connection(H)
        y, aux = self.mlp(x)
        H = GatedResidual.combine(H, y, inj)
        return H, aux, idx_kl


# ----------------------------------------------------------------------------- MTP
class MTPBlock(nn.Module):
    """One QSA+MoE block fed by [enorm(emb(x_{t+1})) ; hnorm(h_t)] per hc stream (llama.cpp graph_mtp)."""

    def __init__(self, c: AlbaConfig):
        super().__init__()
        d, n = c.hidden_size, c.hc_count
        self.n, self.d = n, d
        self.enorm = RMSNorm(d, eps=c.rms_norm_eps)
        self.hnorm = RMSNorm(n * d, eps=c.rms_norm_eps)            # one RMS over the whole hc*d residual
        self.eh_proj = nn.Linear(2 * d, d, bias=False)
        self.layer = DecoderLayer(c, "A", with_ple=False)
        self.hyper_connection_mixer = GatedResidual(c, use_combine=False)

    def forward(self, H, emb_next, cos, sin):
        B, T, _ = H.shape
        h = self.hnorm(H).unflatten(-1, (self.n, self.d))
        e = self.enorm(emb_next).unsqueeze(-2).expand(B, T, self.n, self.d)
        Hm = self.eh_proj(torch.cat([e, h], -1)).flatten(-2)
        Hm, aux, kl = self.layer(Hm, None, cos, sin, use_ple=False)
        return self.hyper_connection_mixer(Hm), aux, kl


# ----------------------------------------------------------------------------- model
class AlbaForCausalLM(nn.Module):
    def __init__(self, c: AlbaConfig):
        super().__init__()
        self.config = c
        ple_layers = {i - 1 for i in c.ple_layer_ids}
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(c, c.layer_kind(i), with_ple=(i in ple_layers)) for i in range(c.num_unique_layers)])
        self.hyper_connection_mixer = GatedResidual(c, use_combine=False)   # acts as the final norm
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        if c.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.mtp = MTPBlock(c) if c.num_mtp_layers > 0 else None
        self._init()

    def _init(self):
        # mirrors Qwen4MoePreTrainedModel._init_weights: normal(std) for linears/embeddings/experts/router,
        # zero-centred norms (weight 0 -> scale 1), zero PLE conv so the module starts as gated value only
        std = self.config.initializer_range
        for name, p in self.named_parameters():
            if p.dim() == 2 and "norm" not in name:
                nn.init.normal_(p, 0.0, std)
            if name.endswith("ple.conv1d.weight"):
                nn.init.zeros_(p)

    def set_gdn_mode(self, mode):
        for m in self.modules():
            if isinstance(m, GatedDeltaNet):
                m.mode = mode

    def set_attention(self, force_dense=None, collect_kl=None):
        for m in self.modules():
            if isinstance(m, Attention):
                if force_dense is not None:
                    m.force_dense = force_dense
                if collect_kl is not None:
                    m.collect_indexer_kl = collect_kl

    def forward(self, ids, labels=None, num_loops=None):
        c = self.config
        R = c.num_loops if num_loops is None else num_loops
        B, T = ids.shape
        cos, sin = rope_cos_sin(T, c.rotary_dim, c.rope_theta)
        H = self.embed_tokens(ids).repeat(1, 1, c.hc_count)                 # hc identical streams
        aux_terms, kl_terms = [], []
        for r in range(R):
            for layer in self.layers:
                H, aux, kl = layer(H, ids, cos, sin, use_ple=(r == 0))
                aux_terms.append(aux)
                if kl is not None:
                    kl_terms.append(kl)
        h = self.hyper_connection_mixer(H)
        logits = self.lm_head(h)
        out = {"logits": logits, "hidden_hc": H}
        if labels is None:
            return out
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1),
                               ignore_index=-100)
        total = loss + c.router_aux_loss_coef * torch.stack(aux_terms).mean()
        out["lm_loss"] = loss
        if self.mtp is not None and T > 2:
            emb_next = self.embed_tokens(ids[:, 1:])
            hm, aux_m, kl_m = self.mtp(H[:, :-1], emb_next, cos[:-1], sin[:-1])
            if kl_m is not None:
                kl_terms.append(kl_m)
            mlog = self.lm_head(hm)
            mloss = F.cross_entropy(mlog[:, :-1].reshape(-1, mlog.shape[-1]).float(), labels[:, 2:].reshape(-1),
                                    ignore_index=-100)
            total = total + c.mtp_loss_weight * mloss
            out["mtp_loss"] = mloss
        if kl_terms:
            out["indexer_kl"] = torch.stack(kl_terms).mean()
            total = total + out["indexer_kl"]
        out["loss"] = total
        return out


# ----------------------------------------------------------------------------- export helper
def unroll(model: AlbaForCausalLM) -> AlbaForCausalLM:
    """Materialise the loops as num_unique_layers*num_loops independent layers (what goes in the GGUF)."""
    c = model.config
    uc = copy.deepcopy(c)
    uc.num_unique_layers = c.num_unique_layers * c.num_loops
    uc.num_loops = 1
    if c.layer_pattern:
        uc.layer_pattern = c.layer_pattern
    um = AlbaForCausalLM(uc)
    src = model.state_dict()
    dst = um.state_dict()
    new = {}
    for k in dst:
        if k.startswith("layers."):
            parts = k.split(".")
            i = int(parts[1])
            phys = i % c.num_unique_layers
            sk = ".".join(["layers", str(phys)] + parts[2:])
            new[k] = src[sk].clone()
        else:
            new[k] = src[k].clone()
    um.load_state_dict(new)
    return um


# ----------------------------------------------------------------------------- accounting
def param_report(model: AlbaForCausalLM):
    """Unique parameters by component, plus 'active per token' (what one token's forward touches)."""
    c = model.config
    seen, buckets = set(), {}

    def add(bucket, p):
        if id(p) in seen:
            return
        seen.add(id(p))
        buckets[bucket] = buckets.get(bucket, 0) + p.numel()

    for name, p in model.named_parameters(remove_duplicate=False):
        if name.startswith("mtp."):
            b = "mtp"
        elif name.startswith("embed_tokens") or name.startswith("lm_head"):
            b = "embedding (tied)" if c.tie_word_embeddings else ("embedding" if "embed" in name else "lm_head")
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
        elif ".mlp.gate_up_proj" in name or ".mlp.down_proj" in name:
            b = "moe_routed_experts"
        elif ".mlp." in name:
            b = "moe_shared_router"
        else:
            b = "other"
        add(b, p)
    inference = sum(v for k, v in buckets.items() if k != "mtp")
    # active per token (per physical pass), counting the loop R times
    E, k = c.num_experts, c.num_experts_per_tok
    per_layer_active = 0
    for layer in model.layers:
        for n_, p in layer.named_parameters():
            if "ple" in n_:
                continue
            if n_ in ("mlp.gate_up_proj", "mlp.down_proj"):
                per_layer_active += p.numel() * k / E
            else:
                per_layer_active += p.numel()
    ple_active = sum(p.numel() for n_, p in model.named_parameters() if ".ple." in n_ and "ngram_embedding" not in n_)
    head = c.vocab_size * c.hidden_size
    final_mixer = sum(p.numel() for p in model.hyper_connection_mixer.parameters())
    active_compute = per_layer_active * c.num_loops + ple_active + head + final_mixer
    active_unique = per_layer_active + ple_active + head + final_mixer
    return {"buckets": buckets, "inference_total": inference, "mtp": buckets.get("mtp", 0),
            "training_total": inference + buckets.get("mtp", 0),
            "active_unique_per_token": int(active_unique), "active_compute_per_token": int(active_compute),
            "unrolled_total": inference + (c.num_loops - 1) * sum(
                p.numel() for n_, p in model.layers.named_parameters() if n_.split(".")[1] != "ple")}
