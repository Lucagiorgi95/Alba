"""Correctness tests for the Alba reference. Run: python reference/test_ref.py  (prints a JSON summary)."""
import json
import time
from pathlib import Path

import torch

from alba_ref import (AlbaConfig, AlbaForCausalLM, NGramEmbedding, gated_delta_rule_chunked,
                        gated_delta_rule_recurrent, param_report, unroll)

torch.manual_seed(0)
torch.set_num_threads(2)
results = {}


def small_cfg(**kw):
    base = dict(vocab_size=512, hidden_size=64, num_unique_layers=4, num_loops=3, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, partial_rotary_factor=0.5, indexer_n_heads=2,
                indexer_head_dim=32, indexer_budget=2048, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=16, linear_value_head_dim=16, gdn_chunk_size=16, num_experts=4,
                num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
                hc_lowrank=8, ngram_vocab_size_base=97, heads_per_ngram=2, eos_token_id=0)
    base.update(kw)
    return AlbaConfig(**base)


# 1) chunked delta rule == recurrent delta rule -------------------------------------------
B, T, H, Dk, Dv = 2, 150, 3, 16, 24
q, k = torch.randn(B, T, H, Dk), torch.randn(B, T, H, Dk)
q, k = q / q.norm(dim=-1, keepdim=True), k / k.norm(dim=-1, keepdim=True)
v = torch.randn(B, T, H, Dv)
g = -torch.rand(B, T, H) * 0.5
beta = torch.rand(B, T, H)
o1, s1 = gated_delta_rule_recurrent(q, k, v, g, beta)
o2, s2 = gated_delta_rule_chunked(q, k, v, g, beta, chunk_size=64)
results["gdn_chunk_vs_recurrent_max_abs_diff"] = float(max((o1 - o2).abs().max(), (s1 - s2).abs().max()))

# 2) model-level: GDN chunk mode == recurrent mode ------------------------------------------
c = small_cfg()
m = AlbaForCausalLM(c).eval()
ids = torch.randint(1, c.vocab_size, (2, 40))
with torch.no_grad():
    a = m(ids)["logits"]
    m.set_gdn_mode("recurrent")
    b = m(ids)["logits"]
    m.set_gdn_mode("chunk")
results["model_gdn_modes_max_abs_diff"] = float((a - b).abs().max())

# 3) QSA == dense causal attention when context <= budget ------------------------------------
with torch.no_grad():
    l_qsa = m(ids)["logits"]
    m.set_attention(force_dense=True)
    l_dense = m(ids)["logits"]
    m.set_attention(force_dense=False)
results["qsa_vs_dense_under_budget_max_abs_diff"] = float((l_qsa - l_dense).abs().max())

# 4) QSA is really sparse when context > budget -----------------------------------------------
cs = small_cfg(indexer_budget=16)
ms = AlbaForCausalLM(cs).eval()
attn = next(mod for mod in ms.modules() if mod.__class__.__name__ == "Attention")
Tl = 96
x = torch.randn(1, Tl, cs.hidden_size)
from alba_ref import rope_cos_sin
cos, sin = rope_cos_sin(Tl, cs.rotary_dim, cs.rope_theta)
with torch.no_grad():
    s = attn.indexer.scores(x, cos, sin)
    mask = attn.indexer.token_mask(s, Tl)[0]
counts = mask.sum(-1)
causal_ok = bool((mask & ~torch.ones(Tl, Tl, dtype=torch.bool).tril()).sum() == 0)
results["qsa_sparse"] = {"budget_tokens": 16, "block": 4, "context": Tl,
                         "max_tokens_attended": int(counts.max()), "limit_budget_plus_tail": 16 + 4 - 1,
                         "dense_rows_before_budget": bool((counts[:16] == torch.arange(1, 17)).all()),
                         "causal": causal_ok}
with torch.no_grad():
    ld = ms(torch.randint(1, cs.vocab_size, (1, Tl)))["logits"]
results["qsa_sparse"]["forward_finite"] = bool(torch.isfinite(ld).all())

# 5) loop == unrolled copy (the export used for GGUF/Ollama) --------------------------------
with torch.no_grad():
    looped = m(ids)["logits"]
    um = unroll(m).eval()
    unrolled = um(ids)["logits"]
results["loop_vs_unrolled_max_abs_diff"] = float((looped - unrolled).abs().max())
results["unrolled_layers"] = len(um.layers)
results["unrolled_ple_layers"] = [i for i, l in enumerate(um.layers) if l.ple is not None]


# 6) PLE hash: vectorised (HF-style) == scalar port of llama.cpp set_input ------------------------
def llamacpp_hash(tokens, emb: NGramEmbedding):
    n_gram, per, eos = emb.ngram_size, emb.per, emb.eos
    M = [int(x) for x in emb.layer_multipliers]
    sizes = [int(x) for x in emb.ngram_heads_vocab_sizes]
    offs = [int(x) for x in emb.ngram_heads_offsets]
    out = []
    for i, tok in enumerate(tokens):
        ctx = [tok]
        cut = False
        for s_ in range(1, n_gram):
            t = tokens[i - s_] if i - s_ >= 0 else -1
            cut = cut or t < 0 or t == eos
            ctx.append(eos if cut else t)
        row = []
        for n in range(2, n_gram + 1):
            mixed = (ctx[0] * M[0]) & ((1 << 64) - 1)
            for j in range(1, n):
                mixed ^= (ctx[j] * M[j]) & ((1 << 64) - 1)
            for gg in range(per):
                h = (n - 2) * per + gg
                row.append(mixed % sizes[h] + offs[h])
        out.append(row)
    return out


emb = NGramEmbedding(small_cfg(vocab_size=32768, ngram_vocab_size_base=33000, heads_per_ngram=8, hidden_size=640))
toks = torch.randint(1, 32768, (1, 300))
toks[0, [0, 57, 58, 200]] = 0                                        # EOS resets
vec = emb.hash_ids(toks)[0].tolist()
ref = llamacpp_hash(toks[0].tolist(), emb)
results["ple_hash_vectorised_vs_llamacpp_scalar_mismatches"] = sum(a_ != b_ for ra, rb in zip(vec, ref) for a_, b_ in zip(ra, rb))
results["ple_head_vocab_sizes"] = [int(x) for x in emb.ngram_heads_vocab_sizes][:4] + ["..."]
results["ple_multipliers_fit_int63"] = all(int(x) * 32767 < (1 << 63) for x in emb.layer_multipliers)

# 7) gradients: everything trains except the indexer (which only learns from its KL loss) -----------
mt = AlbaForCausalLM(small_cfg()).train()
out = mt(ids, labels=ids)
out["loss"].backward()
no_grad = sorted({n.split(".")[-2] if "indexer" in n else n for n, p in mt.named_parameters()
                  if p.grad is None or p.grad.abs().sum() == 0})
results["params_without_lm_grad"] = no_grad
mt.zero_grad(set_to_none=True)
cs2 = small_cfg(indexer_budget=8)
mk = AlbaForCausalLM(cs2).train()
mk.set_attention(collect_kl=True)
o = mk(torch.randint(1, cs2.vocab_size, (2, 64)), labels=torch.randint(1, cs2.vocab_size, (2, 64)))
o["indexer_kl"].backward()
results["indexer_gets_grad_from_kl"] = all(
    p.grad is not None and p.grad.abs().sum() > 0 for n, p in mk.named_parameters() if "indexer" in n)
results["losses_small_model"] = {k_: round(float(v_.detach()), 4) for k_, v_ in o.items() if k_.endswith("loss") or k_ == "indexer_kl"}

# 8) parameter budget of the proposed config --------------------------------------------------
t0 = time.time()
full = AlbaForCausalLM(AlbaConfig(moe_intermediate_size=288, shared_expert_intermediate_size=288,
                                      ngram_vocab_size_base=33000))
rep = param_report(full)
results["alba_150m"] = {k_: (round(v_ / 1e6, 3) if isinstance(v_, (int, float)) else
                               {kk: round(vv / 1e6, 3) for kk, vv in v_.items()}) for k_, v_ in rep.items()}
results["build_seconds_full"] = round(time.time() - t0, 1)

# 9) configs/alba-150m.yaml builds exactly the reference config (needs PyYAML) ---------------------
cfg_path = Path(__file__).resolve().parent.parent / "configs" / "alba-150m.yaml"
try:
    from alba_ref import load_config
    yc = load_config(cfg_path)
    with torch.device("meta"):
        ym = AlbaForCausalLM(yc)
    results["yaml_config_inference_M"] = round(param_report(ym)["inference_total"] / 1e6, 3)
    results["yaml_matches_reference_defaults"] = yc == AlbaConfig()
except ImportError:
    results["yaml_config_inference_M"] = "PyYAML non installato: pip install pyyaml"
print(json.dumps(results, indent=1))
