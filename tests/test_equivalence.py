"""Permanent numerical equivalences of the training model (PROMPT.md, Phase 1)."""
from __future__ import annotations

import pytest
import torch

from alba.config import AlbaConfig, load_config
from alba.modeling import (AlbaForCausalLM, chunk_gated_delta_rule, param_report, recurrent_gated_delta_rule,
                           unroll)
from conftest import ref_state_dict_from_alba, small_cfg

TOL = 1e-4


def _model(c: AlbaConfig, device: str) -> AlbaForCausalLM:
    return AlbaForCausalLM(c).to(device).eval()


# ------------------------------------------------------------------------------------------------------
def test_budget_150m():
    """150M +- 1% inference parameters (MTP excluded) and the numbers recorded in the YAML budget section."""
    from alba.config import load_yaml_section

    c = load_config(eos_token_id=0)
    with torch.device("meta"):
        m = AlbaForCausalLM(c)
    rep = param_report(m)
    inf, mtp = rep["inference_total"] / 1e6, rep["mtp"] / 1e6
    budget = load_yaml_section("budget")
    assert abs(inf - 150.0) <= 1.5
    assert round(inf, 2) == budget["inference_params_M"]
    assert round(mtp, 2) == budget["mtp_params_M"]


def test_budget_matches_reference():
    import alba_ref

    c = load_config(eos_token_id=0)
    with torch.device("meta"):
        ours = param_report(AlbaForCausalLM(c))
        ref = alba_ref.param_report(alba_ref.AlbaForCausalLM(alba_ref.load_config(
            "configs/alba-150m.yaml", eos_token_id=0)))
    assert ours["buckets"] == ref["buckets"]


# ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("hk,hv", [(3, 3), (2, 4)])
def test_gdn_chunk_equals_recurrent(device, hk, hv):
    B, T, Dk, Dv = 2, 150, 16, 16
    q, k = torch.randn(B, T, hk, Dk, device=device), torch.randn(B, T, hk, Dk, device=device)
    v = torch.randn(B, T, hv, Dv, device=device)
    g = -torch.rand(B, T, hv, device=device) * 0.5
    beta = torch.rand(B, T, hv, device=device)
    s0 = torch.randn(B, hv, Dk, Dv, device=device) * 0.1
    o1, s1 = recurrent_gated_delta_rule(q, k, v, g, beta, s0)
    o2, s2 = chunk_gated_delta_rule(q, k, v, g, beta, 64, s0)
    assert (o1 - o2).abs().max() < 1e-4
    assert (s1 - s2).abs().max() < 1e-4


def test_model_gdn_chunk_equals_recurrent(device):
    m = _model(small_cfg(), device)
    ids = torch.randint(1, 512, (2, 70), device=device)
    with torch.no_grad():
        a = m(ids)["logits"]
        m.set_gdn_recurrent(True)
        b = m(ids)["logits"]
    assert (a - b).abs().max() < TOL


# ------------------------------------------------------------------------------------------------------
def test_qsa_equals_dense_under_budget(device):
    m = _model(small_cfg(indexer_budget=2048), device)
    ids = torch.randint(1, 512, (2, 90), device=device)
    with torch.no_grad():
        a = m(ids, attn_mode="sparse")["logits"]
        b = m(ids, attn_mode="dense")["logits"]
    assert (a - b).abs().max() == 0


def test_qsa_sparse_selection(device):
    c = small_cfg(indexer_budget=16, indexer_compress_ratio=4)
    m = _model(c, device)
    att = m.model.layers[3].self_attn
    T = 96
    x = torch.randn(1, T, c.hidden_size, device=device)
    from alba.modeling import rope_tables

    pos = torch.arange(T, device=device)[None]
    cos, sin = rope_tables(pos, c.rotary_dim, c.rope_theta)
    with torch.no_grad():
        iq, ik = att.indexer.project(x, cos, sin)
        s = att.indexer.scores(iq, att.indexer.block_keys(ik, cos, sin), 0)
        mask = att.indexer.token_mask(s, 0, T)[0]
    n = mask.sum(-1)
    assert int(n.max()) == 16 + 3                         # budget + unfinished block
    assert not torch.triu(mask, 1).any()                  # causal
    assert bool(mask[: 16 + 3].sum(-1).eq(torch.arange(1, 20, device=device)).all())   # dense before the budget


# ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["sparse", "dense"])
def test_loop_equals_unrolled(device, mode):
    c = small_cfg(indexer_budget=16)
    m = _model(c, device)
    um = unroll(m).eval()
    assert len(um.model.layers) == c.num_unique_layers * c.num_loops
    assert [i for i, l in enumerate(um.model.layers) if l.ple is not None] == [i - 1 for i in c.ple_layer_ids]
    ids = torch.randint(1, 512, (2, 60), device=device)
    with torch.no_grad():
        a = m(ids, attn_mode=mode)["logits"]
        b = um(ids, attn_mode=mode)["logits"]
    assert (a - b).abs().max() == 0


# ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("budget", [2048, 16])
def test_prefill_equals_decode(device, budget):
    """Full forward == chunked prefill + token-by-token decode with the cache (sparse QSA when budget=16)."""
    c = small_cfg(indexer_budget=budget)
    m = _model(c, device)
    ids = torch.randint(1, 512, (2, 61), device=device)
    ids[0, 20] = c.eos_token_id                            # an EOS inside the prompt resets the n-gram hash
    with torch.no_grad():
        full = m(ids)["logits"]
        cache = m.new_cache()
        parts = [m(ids[:, :37], cache=cache)["logits"]]
        for t in range(37, ids.shape[1]):
            parts.append(m(ids[:, t: t + 1], cache=cache)["logits"])
        inc = torch.cat(parts, 1)
    assert (full - inc).abs().max() < TOL


def test_packed_equals_separate(device):
    """Packed documents (seq_idx) == each document run alone: GDN, convs, attention, RoPE, n-grams restart."""
    c = small_cfg()
    m = _model(c, device)
    lens = [23, 41, 16]
    docs = [torch.randint(1, 512, (1, n), device=device) for n in lens]
    packed = torch.cat(docs, 1)
    seq_idx = torch.cat([torch.full((1, n), i, device=device) for i, n in enumerate(lens)], 1)
    with torch.no_grad():
        a = m(packed, seq_idx=seq_idx, attn_mode="dense")["logits"]
        b = torch.cat([m(d, attn_mode="dense")["logits"] for d in docs], 1)
    assert (a - b).abs().max() < TOL


def test_matches_reference(device):
    """Same weights, same logits and losses as the validated reference implementation (dense and sparse QSA)."""
    import alba_ref

    c = small_cfg(indexer_budget=16)
    m = _model(c, device)
    rc = alba_ref.AlbaConfig(**{k: v for k, v in c.to_dict().items() if k in alba_ref.AlbaConfig.__dataclass_fields__})
    rm = alba_ref.AlbaForCausalLM(rc).eval()
    sd = {k: v.cpu() for k, v in ref_state_dict_from_alba(m.state_dict()).items()}
    missing, unexpected = rm.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("lm_head") for k in missing)
    ids = torch.randint(1, 512, (2, 50))
    ids[1, 10] = c.eos_token_id
    with torch.no_grad():
        ours = m(ids.to(device), labels=ids.to(device))
        ours_logits = m(ids.to(device))["logits"].cpu()
        ref = rm(ids, labels=ids)
    assert (ours_logits - ref["logits"]).abs().max() < TOL
    assert abs(float(ours["lm_loss"]) - float(ref["lm_loss"])) < TOL
    assert abs(float(ours["mtp_loss"]) - float(ref["mtp_loss"])) < TOL


# ------------------------------------------------------------------------------------------------------
def test_gradients(device):
    """Everything trains from the LM loss except the indexer, which learns only from its KL."""
    c = small_cfg(indexer_budget=8)
    m = AlbaForCausalLM(c).to(device).train()
    ids = torch.randint(1, 512, (2, 64), device=device)
    m(ids, labels=ids)["loss"].backward()
    no_grad = {n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0}
    allowed = {n for n in no_grad if ".indexer." in n or n.endswith("ple.norm_conv.weight")}
    assert no_grad == allowed
    m.zero_grad(set_to_none=True)
    out = m(ids, labels=ids, collect_kl=True)
    out["indexer_kl"].backward()
    for n, p in m.named_parameters():
        if ".indexer." in n:
            assert p.grad is not None and p.grad.abs().sum() > 0, n
        elif p.grad is not None:
            assert p.grad.abs().sum() == 0, n             # the KL does not leak into the backbone


def test_checkpointing_same_grads(device):
    c = small_cfg()
    m = AlbaForCausalLM(c).to(device).train()
    ids = torch.randint(1, 512, (2, 40), device=device)
    m(ids, labels=ids)["loss"].backward()
    g1 = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    m.model.gradient_checkpointing = True
    m(ids, labels=ids)["loss"].backward()
    for n, p in m.named_parameters():
        if n in g1:
            assert (p.grad - g1[n]).abs().max() < 1e-5, n


@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped GEMM path is GPU only")
def test_grouped_mm_equals_loop():
    c = small_cfg()
    m = AlbaForCausalLM(c).cuda().eval()
    ids = torch.randint(1, 512, (2, 50), device="cuda")
    with torch.no_grad():
        a = m(ids)["logits"]
        m.set_grouped_mm(False)
        b = m(ids)["logits"]
    assert (a - b).abs().max() < TOL
