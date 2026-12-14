"""Shared fixtures. Device: ALBA_TEST_DEVICE (default cpu). Small configs keep every test under a few seconds."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

# The equivalence tests check the math at 1e-4 against the PyTorch kernels and the reference; FLA's Triton kernels
# (TF32 / bf16 products, ~1e-3) have their own relative-tolerance tests in test_fla.py, which pick FLA explicitly.
os.environ.setdefault("ALBA_GDN_BACKEND", "torch")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference"))

from alba.config import AlbaConfig  # noqa: E402

DEVICE = os.environ.get("ALBA_TEST_DEVICE", "cpu")


def small_cfg(**kw) -> AlbaConfig:
    # 8 indexer heads: a block score is a sum of ReLUs, exactly 0 with probability 2^-heads on random weights,
    # and the QSA top-k breaks exact ties differently on CPU, ROCm and CUDA (reports/01_modello_export.md).
    # With 2 heads the sparse-path comparisons depended on the device's tie-breaking.
    base = dict(vocab_size=512, hidden_size=64, num_unique_layers=4, num_loops=3, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, partial_rotary_factor=0.5, indexer_n_heads=8,
                indexer_head_dim=32, indexer_budget=2048, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=16, linear_value_head_dim=16, gdn_chunk_size=16, num_experts=4,
                num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
                hc_lowrank=8, ngram_vocab_size_base=97, heads_per_ngram=2, eos_token_id=0, mrope_section=(3, 3, 2),
                split_ngram_parts=1)
    base.update(kw)
    return AlbaConfig(**base)


@pytest.fixture
def device() -> str:
    return DEVICE


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def ref_state_dict_from_alba(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename Alba (HF runtime) parameters to reference/alba_ref.py names."""
    out = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("model."):
            nk = nk[len("model."):]
        nk = nk.replace(".mlp.gate.weight", ".mlp.gate_weight")
        nk = nk.replace(".mlp.experts.gate_up_proj", ".mlp.gate_up_proj")
        nk = nk.replace(".mlp.experts.down_proj", ".mlp.down_proj")
        out[nk] = v
    return out
