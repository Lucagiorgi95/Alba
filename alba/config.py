"""Alba configuration: read from configs/*.yaml (the single source of truth) and mapped to the official
transformers `Qwen4MoeTextConfig` for the unrolled export.

Field names follow `Qwen4MoeTextConfig` (transformers models/qwen4_moe) wherever they exist.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "alba-150m.yaml"


@dataclass
class AlbaConfig:
    # --- core -----------------------------------------------------------------------------------------
    vocab_size: int = 32768
    hidden_size: int = 640
    num_unique_layers: int = 8            # physical layers of the looped core
    num_loops: int = 3                    # R: the core is applied R times with the same weights
    full_attention_interval: int = 4      # 3 Gated DeltaNet + 1 QSA
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    max_position_embeddings: int = 8192
    # --- Gated DeltaNet -------------------------------------------------------------------------------
    linear_num_key_heads: int = 10
    linear_num_value_heads: int = 20
    linear_key_head_dim: int = 64
    linear_value_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"
    gdn_chunk_size: int = 64
    # --- QSA: gated attention + indexer ---------------------------------------------------------------
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 128
    partial_rotary_factor: float = 0.5
    rope_theta: float = 1.0e7
    mrope_section: tuple[int, ...] = (11, 11, 10)
    mrope_interleaved: bool = True
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    # --- MoE ------------------------------------------------------------------------------------------
    num_experts: int = 16
    num_experts_per_tok: int = 4
    moe_intermediate_size: int = 288
    shared_expert_intermediate_size: int = 288
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 1e-3
    # --- hyper-connections ----------------------------------------------------------------------------
    hc_count: int = 4
    hc_lowrank: int = 80
    # --- PLE n-gram embedding (1-based layer ids; applied in the first loop only) ----------------------
    ple_layer_ids: tuple[int, ...] = (2,)
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 33000
    make_ngram_vocab_size_divisible_by: int = 128
    ple_conv_kernel_size: int = 4
    seed: int = 1234
    eos_token_id: int | None = None
    bos_token_id: int | None = None
    pad_token_id: int | None = None
    # --- MTP (training only) --------------------------------------------------------------------------
    num_mtp_layers: int = 1
    mtp_loss_weight: float = 0.3
    # --- loop rules -----------------------------------------------------------------------------------
    ple_first_loop_only: bool = True
    # --- export ---------------------------------------------------------------------------------------
    split_ngram_parts: int = 16           # PLE table shards written by save_pretrained (must divide the rows)

    def __post_init__(self) -> None:
        self.mrope_section = tuple(self.mrope_section)
        self.ple_layer_ids = tuple(sorted(set(self.ple_layer_ids)))
        self.validate()

    # ------------------------------------------------------------------------------------------------
    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def ple_embed_dim(self) -> int:
        return self.hidden_size

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def num_logical_layers(self) -> int:
        return self.num_unique_layers * self.num_loops

    def layer_type(self, i: int) -> str:
        """HF layer type of physical (or unrolled) layer i."""
        return "indexed_attention" if (i + 1) % self.full_attention_interval == 0 else "linear_attention"

    @property
    def layer_types(self) -> list[str]:
        return [self.layer_type(i) for i in range(self.num_unique_layers)]

    def validate(self) -> None:
        """The llama.cpp `qwen4exp` loader constraints (PROMPT.md, section 4) plus the loop rules."""
        if self.hc_count <= 1 or self.hc_lowrank <= 0:
            raise ValueError("qwen4exp needs hc_count > 1 and hc_lowrank > 0")
        if self.indexer_kv_heads != 1:
            raise ValueError("qwen4exp QSA needs indexer_kv_heads = 1")
        if self.indexer_compress_ratio < 2 or self.indexer_budget % self.indexer_compress_ratio:
            raise ValueError("indexer_budget must be divisible by indexer_compress_ratio (> 1)")
        if self.rotary_dim > self.indexer_head_dim:
            raise ValueError("rotary dim must fit the indexer head")
        if self.linear_key_head_dim != self.linear_value_head_dim:
            raise ValueError("qwen4exp needs equal key and value head dims in Gated DeltaNet")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear value heads must be a multiple of key heads")
        if self.num_unique_layers % self.full_attention_interval:
            raise ValueError("the physical core must hold whole [GDN.., QSA] groups so the unrolled pattern is periodic")
        if len(self.ple_layer_ids) > 1:
            raise ValueError("qwen4exp supports exactly one PLE layer")
        for lid in self.ple_layer_ids:
            if not 1 <= lid <= self.num_unique_layers or self.layer_type(lid - 1) != "linear_attention":
                raise ValueError(f"PLE layer {lid} must be a Gated DeltaNet layer of the physical core")
        if self.ple_layer_ids:
            if self.ngram_heads > 64 or self.ple_embed_dim % self.ngram_heads:
                raise ValueError("(ngram_size-1)*heads_per_ngram must be <= 64 and divide ple_embed_dim")
        if self.output_gate_type not in ("sigmoid", "silu"):
            raise ValueError("output_gate_type must be sigmoid or silu")
        if not self.ple_first_loop_only:
            raise ValueError("PLE on every loop cannot be exported: llama.cpp supports a single PLE layer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def replace(self, **kw: Any) -> "AlbaConfig":
        return dataclasses.replace(self, **kw)

    # ------------------------------------------------------------------------------------------------
    def hf_text_config_dict(self) -> dict[str, Any]:
        """Kwargs of the unrolled `Qwen4MoeTextConfig`: num_loops * num_unique_layers independent layers."""
        if self.eos_token_id is None:
            raise ValueError("eos_token_id must be set before export (the PLE hash resets on it)")
        n = self.num_logical_layers
        return dict(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=n,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            hidden_act=self.hidden_act,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            rms_norm_eps=self.rms_norm_eps,
            tie_word_embeddings=self.tie_word_embeddings,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": self.rope_theta,
                "partial_rotary_factor": self.partial_rotary_factor,
                "mrope_section": list(self.mrope_section),
                "mrope_interleaved": self.mrope_interleaved,
            },
            linear_conv_kernel_dim=self.linear_conv_kernel_dim,
            linear_key_head_dim=self.linear_key_head_dim,
            linear_value_head_dim=self.linear_value_head_dim,
            linear_num_key_heads=self.linear_num_key_heads,
            linear_num_value_heads=self.linear_num_value_heads,
            moe_intermediate_size=self.moe_intermediate_size,
            shared_expert_intermediate_size=self.shared_expert_intermediate_size,
            num_experts=self.num_experts,
            num_experts_per_tok=self.num_experts_per_tok,
            norm_topk_prob=self.norm_topk_prob,
            router_aux_loss_coef=self.router_aux_loss_coef,
            layer_types=[self.layer_type(i) for i in range(n)],
            hc_count=self.hc_count,
            hc_lowrank=self.hc_lowrank,
            ple_layer_ids=list(self.ple_layer_ids),       # unchanged: PLE lives only in the first loop
            ple_embed_dim=self.ple_embed_dim,
            ple_conv_kernel_size=self.ple_conv_kernel_size,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
            ngram_vocab_size_base=self.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by=self.make_ngram_vocab_size_divisible_by,
            seed=self.seed,
            split_ngram_parts=self.split_ngram_parts,
            indexer_n_heads=self.indexer_n_heads,
            indexer_kv_heads=self.indexer_kv_heads,
            indexer_head_dim=self.indexer_head_dim,
            indexer_budget=self.indexer_budget,
            indexer_compress_ratio=self.indexer_compress_ratio,
            output_gate_type=self.output_gate_type,
            eos_token_id=self.eos_token_id,
            bos_token_id=self.bos_token_id,
            pad_token_id=self.pad_token_id,
        )


def load_config(path: str | os.PathLike = DEFAULT_CONFIG, **overrides: Any) -> AlbaConfig:
    """Build an AlbaConfig from a YAML file (sections `model` and `loop`); unknown keys are rejected
    unless listed as informational (budget/training/export sections are read by other tools)."""
    import yaml

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    names = {fl.name for fl in dataclasses.fields(AlbaConfig)}
    informational = {"num_unique_layers_note", "export_mode"}
    kw: dict[str, Any] = {}
    for section in ("model", "loop"):
        for k, v in (raw.get(section) or {}).items():
            if k in names:
                if v is not None:
                    kw[k] = tuple(v) if isinstance(v, list) else v
            elif k not in informational:
                raise KeyError(f"{path}: unknown key {section}.{k}")
    kw.update(overrides)
    return AlbaConfig(**kw)


def load_yaml_section(section: str, path: str | os.PathLike = DEFAULT_CONFIG) -> dict[str, Any]:
    import yaml

    with open(path, encoding="utf-8") as f:
        return dict(yaml.safe_load(f).get(section) or {})


__all__ = ["AlbaConfig", "load_config", "load_yaml_section", "DEFAULT_CONFIG", "ROOT"]
