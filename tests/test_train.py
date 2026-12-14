"""Phase 4 training loop: Muon, packing, schedule, and an exact resume on a tiny model (CPU)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from alba import train as T
from alba.modeling import AlbaForCausalLM
from alba.muon import build_optimizers, newton_schulz, splitter
from conftest import small_cfg

SMALL = dict(vocab_size=512, hidden_size=64, num_unique_layers=4, num_loops=3, num_attention_heads=2,
             num_key_value_heads=1, head_dim=32, partial_rotary_factor=0.5, indexer_n_heads=8, indexer_head_dim=32,
             indexer_budget=2048, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
             linear_value_head_dim=16, gdn_chunk_size=16, num_experts=4, num_experts_per_tok=2,
             moe_intermediate_size=32, shared_expert_intermediate_size=32, hc_lowrank=8, ngram_vocab_size_base=97,
             heads_per_ngram=2, mrope_section=[3, 3, 2], split_ngram_parts=1)


def test_newton_schulz_is_near_orthogonal():
    torch.manual_seed(0)
    for shape in [(64, 32), (32, 64), (3, 16, 24)]:
        s = torch.linalg.svdvals(newton_schulz(torch.randn(*shape)).float())
        assert s.min() > 0.5 and s.max() < 1.3, (shape, s.min(), s.max())


def test_muon_covers_every_matrix_and_keeps_shapes():
    c = small_cfg()
    m = AlbaForCausalLM(c)
    muon, adamw, rep = build_optimizers(m, 1e-3, 0.1)
    n_all = sum(p.numel() for p in m.parameters())
    assert sum(v["params"] for v in rep.values()) == n_all
    for n, p in m.named_parameters():
        if any(p is q for g in muon.param_groups for q in g["params"]):
            assert splitter(n, c)(torch.randn_like(p), 5).shape == p.shape, n
    names = {n for n, p in m.named_parameters() if any(p is q for g in muon.param_groups for q in g["params"])}
    assert any(n.endswith("experts.gate_up_proj") for n in names)
    assert not any("embed_tokens" in n or "ngram_embedding" in n or ".gate.weight" in n for n in names)


def test_pack_inputs():
    ids = torch.tensor([[5, 6, 0, 7, 8, 0, 9]])
    seq_idx, labels = T.pack_inputs(ids)
    assert seq_idx.tolist() == [[0, 0, 0, 1, 1, 1, 2]]
    assert labels.tolist() == [[5, 6, 0, -100, 8, 0, -100]]


def test_wsd_schedule():
    lrs = [T.wsd_lr(s, 100, 1.0, 0.1, 0.2, 0.0) for s in range(100)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == 1.0 and lrs[50] == 1.0
    assert lrs[80] == 1.0 and lrs[99] == pytest.approx(0.05) and all(a >= b for a, b in zip(lrs[10:], lrs[11:]))


def _shards(root: Path, vocab: int, L: int) -> None:
    rng = np.random.default_rng(0)
    groups = {}
    for name in ("code-a", "text-b"):
        for split in ("train", "val"):
            docs = [np.append(rng.integers(1, vocab, rng.integers(10, 50)), 0) for _ in range(60)]
            flat = np.concatenate(docs).astype(np.uint16)
            (root / split).mkdir(parents=True, exist_ok=True)
            flat.tofile(root / split / f"{name}.bin")
            np.save(root / split / f"{name}.idx.npy", np.concatenate([[0], np.cumsum([len(d) for d in docs])]))
        groups[name] = {"train_tokens": len(flat)}
    (root / "manifest.json").write_text(json.dumps({"groups": groups, "eos_id": 0, "tokenizer_sha256": "test",
                                                    "config_sha256": "test"}))


def _run(cfg_path: Path, *extra: str) -> None:
    argv = sys.argv
    sys.argv = ["alba.train", "--config", str(cfg_path), *extra]
    try:
        T.main()
    finally:
        sys.argv = argv


def test_train_resume_is_exact(tmp_path):
    L = 64
    _shards(tmp_path / "tokens", 512, L)
    cfg = yaml.safe_load((Path(T.ROOT) / "configs" / "train.yaml").read_text(encoding="utf-8"))
    cfg.update(data=str(tmp_path / "tokens"), out_dir=str(tmp_path / "runs"), device="cpu", seq_len=L,
               batch_tokens=4 * L, micro_batch=2, compile=False, checkpointing=False, gdn_backend="torch",
               model_overrides=SMALL, log_every=1, eval_every=3, eval_windows_per_group=2, ckpt_every_frac=0.001,
               keep_last=2, milestone_every_frac=1.0, max_tokens=8 * 4 * L)
    for name in ("full", "split"):
        c = dict(cfg, run_name=name)
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(c))
    _run(tmp_path / "full.yaml")
    _run(tmp_path / "split.yaml", "--max-steps", "3")
    _run(tmp_path / "split.yaml")                         # resumes from step 3
    full = torch.load(T.latest_ckpt(tmp_path / "runs" / "full" / "ckpt"), weights_only=False)
    split = torch.load(T.latest_ckpt(tmp_path / "runs" / "split" / "ckpt"), weights_only=False)
    assert full["step"] == split["step"] == 8
    for k, v in full["model"].items():
        assert torch.equal(v, split["model"][k]), k
    log = [json.loads(x) for x in (tmp_path / "runs" / "full" / "train.jsonl").read_text().splitlines()]
    assert log[-1]["loss"] < log[0]["loss"]
    assert all(np.isfinite(r["loss"]) for r in log)
