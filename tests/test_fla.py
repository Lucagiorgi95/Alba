"""flash-linear-attention backend of the Gated DeltaNet == the PyTorch kernels (GPU with FLA only).

FLA's Triton kernels multiply fp32 inputs in TF32 and bf16 inputs in bf16, so the comparisons are relative
(||a - b|| / ||b||), not the 1e-4 absolute of the fp32 equivalences."""
from __future__ import annotations

import pytest
import torch

from alba.modeling import AlbaForCausalLM, chunk_gated_delta_rule, fla_available
from conftest import small_cfg

pytestmark = pytest.mark.skipif(not (fla_available() and torch.cuda.is_available()),
                                reason="needs flash-linear-attention and a GPU")

REL = {torch.float32: 5e-3, torch.bfloat16: 3e-2}


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kernel_matches_torch(dtype):
    from alba.modeling import _fla_chunk

    torch.manual_seed(0)
    B, T, Hk, Hv, D = 2, 300, 2, 4, 64
    q, k = torch.randn(B, T, Hk, D, device="cuda"), torch.randn(B, T, Hk, D, device="cuda")
    v = torch.randn(B, T, Hv, D, device="cuda")
    g = -torch.rand(B, T, Hv, device="cuda") * 0.5
    beta = torch.rand(B, T, Hv, device="cuda")
    s0 = torch.randn(B, Hv, D, D, device="cuda") * 0.1
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    o_ref, s_ref = chunk_gated_delta_rule(*leaves, g, beta, 64, s0)
    (o_ref.square().sum() + s_ref.square().sum()).backward()
    grads_ref = [t.grad.clone() for t in leaves]
    leaves2 = [t.clone().to(dtype).requires_grad_() for t in (q, k, v)]
    o, s = _fla_chunk(*leaves2, g, beta.to(dtype), scale=D ** -0.5, initial_state=s0, output_final_state=True,
                      use_qk_l2norm_in_kernel=True)
    (o.float().square().sum() + s.float().square().sum()).backward()
    assert rel(o, o_ref) < REL[dtype]
    assert rel(s, s_ref) < REL[dtype]
    for a, b in zip(leaves2, grads_ref):
        assert rel(a.grad, b) < 3 * REL[dtype]


def _pair(**kw):
    c = small_cfg(**kw)
    torch.manual_seed(0)
    a = AlbaForCausalLM(c).cuda().eval()
    b = AlbaForCausalLM(c).cuda().eval()
    b.load_state_dict(a.state_dict())
    a.set_gdn_backend("fla")
    b.set_gdn_backend("torch")
    return c, a, b


def test_model_fla_matches_torch():
    c, a, b = _pair()
    ids = torch.randint(1, c.vocab_size, (2, 130), device="cuda")
    with torch.no_grad():
        assert rel(a(ids)["logits"], b(ids)["logits"]) < REL[torch.float32]


def test_model_fla_bf16_training_step():
    c, a, b = _pair()
    a.train(), b.train()
    ids = torch.randint(1, c.vocab_size, (2, 130), device="cuda")
    for m in (a, b):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m(ids, labels=ids)["loss"].backward()
    ga = torch.cat([p.grad.flatten() for p in a.parameters() if p.grad is not None])
    gb = torch.cat([p.grad.flatten() for p in b.parameters() if p.grad is not None])
    assert rel(ga, gb) < REL[torch.bfloat16]


def test_fla_packed_equals_separate():
    """seq_idx -> cu_seqlens: each document restarts from a zero state, like separate runs."""
    c, a, _ = _pair()
    lens = [23, 41, 16]
    docs = [torch.randint(1, c.vocab_size, (1, n), device="cuda") for n in lens]
    seq_idx = torch.cat([torch.full((1, n), i, device="cuda") for i, n in enumerate(lens)], 1)
    with torch.no_grad():
        packed = a(torch.cat(docs, 1), seq_idx=seq_idx, attn_mode="dense")["logits"]
        sep = torch.cat([a(d, attn_mode="dense")["logits"] for d in docs], 1)
    assert rel(packed, sep) < REL[torch.float32]


def test_fla_prefill_then_decode():
    c, a, b = _pair()
    ids = torch.randint(1, c.vocab_size, (2, 61), device="cuda")
    with torch.no_grad():
        full = b(ids)["logits"]
        cache = a.new_cache()
        parts = [a(ids[:, :37], cache=cache)["logits"]]
        for t in range(37, ids.shape[1]):
            parts.append(a(ids[:, t: t + 1], cache=cache)["logits"])
    assert rel(torch.cat(parts, 1), full) < REL[torch.float32]
