"""Training model with loop <-> official transformers Qwen4MoeForCausalLM (unrolled), F32.
Threshold (PROMPT.md, section 6): max |delta logit| <= 1e-4 and 100% top-1 agreement."""
from __future__ import annotations

import pytest
import torch

from alba.modeling import AlbaForCausalLM
from conftest import small_cfg

transformers = pytest.importorskip("transformers")

from alba.export_hf import build_hf_model, export_hf  # noqa: E402

TOL = 1e-4
HF_KERNEL_NAMES = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
                   "causal_conv1d_update", "causal_conv1d_forward")


@pytest.fixture(autouse=True)
def hf_torch_kernels(monkeypatch):
    """The reference is transformers' own PyTorch path. When flash-linear-attention / causal-conv1d are installed
    (Linux + NVIDIA), transformers dispatches to their Triton kernels, which compute fp32 products in TF32
    (~1e-3 relative): parity against them is a kernel-accuracy question, not an export one."""
    import inspect

    from transformers.models.qwen4_moe import modeling_qwen4_moe as mod

    for name in HF_KERNEL_NAMES:
        fn = getattr(mod, name, None)
        if fn is not None and hasattr(fn, "__wrapped__"):
            monkeypatch.setattr(mod, name, inspect.unwrap(fn))


def _compare(m: AlbaForCausalLM, hf, ids: torch.Tensor) -> tuple[float, float]:
    with torch.no_grad():
        a = m(ids)["logits"].float()
        b = hf(input_ids=ids).logits.float()
    agree = int((a.argmax(-1) == b.argmax(-1)).sum())
    return float((a - b).abs().max()), agree / a[..., 0].numel()


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("T", [40, 97])            # budget 16: T=97 exercises the sparse selection
def test_loop_vs_hf_unrolled(device, attn, T):
    c = small_cfg(indexer_budget=16)
    m = AlbaForCausalLM(c).to(device).eval()
    hf = build_hf_model(m, torch.float32, attn).to(device)
    ids = torch.randint(1, c.vocab_size, (2, T), device=device)
    ids[0, 13] = c.eos_token_id
    dmax, top1 = _compare(m, hf, ids)
    assert dmax <= TOL, dmax
    assert top1 == 1.0


def test_hf_generate_cache_matches(device):
    """HF incremental decoding with its own cache agrees with our cached decoding (greedy, 20 tokens)."""
    c = small_cfg(indexer_budget=16)
    m = AlbaForCausalLM(c).to(device).eval()
    hf = build_hf_model(m, torch.float32, "eager").to(device)
    ids = torch.randint(1, c.vocab_size, (1, 30), device=device)
    with torch.no_grad():
        hf_out = hf.generate(ids, max_new_tokens=20, do_sample=False, use_cache=True)[0, 30:]
        cache, toks, cur = m.new_cache(), [], ids
        for _ in range(20):
            nxt = m(cur, cache=cache)["logits"][:, -1].argmax(-1, keepdim=True)
            toks.append(nxt)
            cur = nxt
    assert torch.equal(hf_out, torch.cat(toks, 1)[0])


def test_save_pretrained_roundtrip(tmp_path, device):
    c = small_cfg(indexer_budget=16, split_ngram_parts=2)
    m = AlbaForCausalLM(c).eval()
    out = export_hf(m, tmp_path / "hf")
    files = {p.name for p in out.iterdir()}
    assert "config.json" in files and any(f.endswith(".safetensors") for f in files)
    from safetensors import safe_open

    names = set()
    for f in out.glob("*.safetensors"):
        with safe_open(f, "pt") as sf:
            names |= set(sf.keys())
    assert sum(".ngram_embedding.shard_" in n for n in names) == 2      # the layout llama.cpp's converter reads
    assert not any(n.startswith("mtp.") for n in names)
    hf = transformers.Qwen4MoeForCausalLM.from_pretrained(out, torch_dtype=torch.float32).to(device).eval()
    ids = torch.randint(1, c.vocab_size, (2, 70), device=device)
    dmax, top1 = _compare(m.to(device), hf, ids)
    assert dmax <= TOL and top1 == 1.0
