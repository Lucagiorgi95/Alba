"""PLE n-gram hash: vectorised (training) == scalar port of llama.cpp == transformers Qwen4MoeTextNGramEmbedding."""
from __future__ import annotations

import pytest
import torch

from alba.modeling import NGramEmbedding
from conftest import small_cfg

MASK64 = (1 << 64) - 1


def llamacpp_hash(tokens: list[int], emb: NGramEmbedding) -> list[list[int]]:
    """Scalar port of llama.cpp qwen4exp PLE row computation (set_input): the context is cut at EOS."""
    n_gram, per, eos = emb.ngram_size, emb.per, emb.eos
    M = [int(x) for x in emb.layer_multipliers]
    sizes = [int(x) for x in emb.ngram_heads_vocab_sizes]
    offs = [int(x) for x in emb.ngram_heads_offsets]
    out = []
    for i, tok in enumerate(tokens):
        ctx, cut = [tok], False
        for s in range(1, n_gram):
            t = tokens[i - s] if i - s >= 0 else -1
            cut = cut or t < 0 or t == eos
            ctx.append(eos if cut else t)
        row = []
        for n in range(2, n_gram + 1):
            mixed = (ctx[0] * M[0]) & MASK64
            for j in range(1, n):
                mixed ^= (ctx[j] * M[j]) & MASK64
            if mixed >= 1 << 63:                      # int64 semantics, then python-style modulo like torch
                mixed -= 1 << 64
            for g in range(per):
                h = (n - 2) * per + g
                row.append(mixed % sizes[h] + offs[h])
        out.append(row)
    return out


def _emb():
    return NGramEmbedding(small_cfg(vocab_size=32768, ngram_vocab_size_base=33000, heads_per_ngram=8, hidden_size=640))


def _tokens():
    toks = torch.randint(1, 32768, (1, 300))
    toks[0, [0, 57, 58, 200]] = 0                     # EOS resets, including two in a row
    return toks


def test_hash_matches_llamacpp_scalar(device):
    emb = _emb().to(device)
    toks = _tokens()
    vec = emb.hash_ids(toks.to(device))[0][0].tolist()
    assert vec == llamacpp_hash(toks[0].tolist(), emb)


def test_hash_streaming_matches_full(device):
    """Hashing in pieces with the cached context equals hashing the whole sequence (decode path)."""
    emb = _emb().to(device)
    toks = _tokens().to(device)
    full = emb.hash_ids(toks)[0]
    ctx, parts = None, []
    for a, b in [(0, 1), (1, 58), (58, 59), (59, 300)]:
        rows, ctx = emb.hash_ids(toks[:, a:b], ctx)
        parts.append(rows)
    assert torch.equal(full, torch.cat(parts, 1))


def test_hash_matches_transformers(device):
    transformers = pytest.importorskip("transformers")
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

    c = small_cfg(vocab_size=32768, ngram_vocab_size_base=33000, heads_per_ngram=8, hidden_size=640)
    hf_cfg = transformers.Qwen4MoeTextConfig(**c.hf_text_config_dict())
    hf = Qwen4MoeTextNGramEmbedding(hf_cfg, hf_cfg.ple_embed_dim, layer_idx=1, ple_layer_index=0).to(device)
    ours = NGramEmbedding(c).to(device)
    for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        assert getattr(hf, name).tolist() == getattr(ours, name).tolist(), name
    hf.ngram_embedding.weight.data.copy_(ours.ngram_embedding.weight.data)
    toks = _tokens().to(device)
    with torch.no_grad():
        a = hf(toks, None)
        b = ours(toks)[0]
    assert torch.equal(a, b)
