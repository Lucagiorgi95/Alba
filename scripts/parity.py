"""Three-way logit parity: Alba with loop <-> official HF (unrolled) <-> llama.cpp GGUF (PROMPT.md, section 6).

    python scripts/parity.py --checkpoint checkpoints/random-g1.pt --hf outputs/hf/random-g1 \
        --gguf F32=outputs/gguf/random-g1-f32.gguf F16=outputs/gguf/random-g1-f16.gguf --out reports/g1/parity.json

Prompts: Italian (PROMPT.md), English (llama.cpp docs/build.md at the pinned commit; LICENSE is too short), code (reference/alba_ref.py), cut to each length of
export.parity.prompt_lengths. llama.cpp tokenizes the prompt itself (llama-results); both PyTorch models are then
run on exactly those token ids, so the comparison is on identical inputs. Tokenizer agreement is reported too.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "third_party" / "llama.cpp" / "gguf-py"))

from alba.checkpoint import load_model  # noqa: E402
from alba.config import load_yaml_section  # noqa: E402

SOURCES = {"it": ROOT / "PROMPT.md", "en": ROOT / "third_party" / "llama.cpp" / "docs" / "build.md",
           "code": ROOT / "reference" / "alba_ref.py"}
DEFAULT_BIN = ROOT / "third_party" / "bin" / "b13267" / "cpu" / "llama-results.exe"


def make_prompts(tokenizer_json: Path, lengths: list[int], workdir: Path) -> dict[str, dict]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    prompts = {}
    for name, src in SOURCES.items():
        text = src.read_text(encoding="utf-8")
        ids = tok.encode(text).ids
        for n in lengths:
            if len(ids) < n:
                raise ValueError(f"{src} has only {len(ids)} tokens < {n}")
            cut = tok.decode(ids[:n]).rstrip("\n")           # llama.cpp's -f drops one trailing newline
            path = workdir / f"{name}_{n}.txt"
            path.write_bytes(cut.encode("utf-8"))
            prompts[f"{name}_{n}"] = {"file": path, "hf_ids": tok.encode(cut).ids}
    return prompts


def run_llama(bin_path: Path, gguf: Path, prompt: Path, out: Path, ctx: int, ubatch: int, threads: int,
              cache_type: str, extra: list[str]) -> dict:
    from gguf import GGUFReader

    cmd = [str(bin_path), "-m", str(gguf), "-f", str(prompt), "-o", str(out), "-c", str(ctx), "-b", str(ctx),
           "-ub", str(ubatch), "-t", str(threads), "-ctk", cache_type, "-ctv", cache_type, *extra]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"llama-results failed ({proc.returncode}):\n{proc.stderr[-3000:]}")
    r = GGUFReader(str(out))
    t = {x.name: x for x in r.tensors}
    tokens = np.array(t["tokens"].data).reshape(-1).astype(np.int64)
    logits = np.array(t["logits"].data, dtype=np.float32).reshape(len(tokens), -1)   # token-major in memory
    return {"tokens": tokens, "logits": logits, "seconds": time.time() - t0, "cmd": " ".join(cmd)}


def ppl(logits: torch.Tensor, ids: torch.Tensor) -> float:
    return math.exp(float(F.cross_entropy(logits[:-1].double(), ids[1:])))


def compare(ref: torch.Tensor, other: torch.Tensor, ids: torch.Tensor) -> dict:
    ref, other = ref.double(), other.double()
    p_ref, p_oth = ppl(ref, ids), ppl(other, ids)
    return {"max_abs_logit": float((ref - other).abs().max()),
            "mean_abs_logit": float((ref - other).abs().mean()),
            "ref_logit_absmax": float(ref.abs().max()),
            "top1": int((ref.argmax(-1) == other.argmax(-1)).sum()) / ref.shape[0],
            "ppl_ref": p_ref, "ppl": p_oth, "ppl_rel": abs(p_oth - p_ref) / p_ref}


def passes(m: dict, thr: dict) -> bool:
    return all(m[k] >= v if k == "top1" else m[k] <= v for k, v in thr.items())


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--hf", required=True, help="exported HF directory (also holds tokenizer.json)")
    ap.add_argument("--gguf", nargs="+", required=True, help="LABEL=path, LABEL in F32/F16/Q8_0/Q4_K_M")
    ap.add_argument("--llama-bin", default=str(DEFAULT_BIN))
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--lengths", type=int, nargs="*", default=None, help="prompt lengths (default: from the config)")
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--cache-type", default="f32", help="llama.cpp KV cache type (its default is f16)")
    ap.add_argument("--flash-attn", choices=["on", "off", "auto"], default="off",
                    help="llama.cpp flash attention (the CPU kernel rounds Q to F16: off for F32 parity)")
    ap.add_argument("--indexer-budget", type=int, default=None,
                    help="override the QSA budget in all three (e.g. 4096 = dense attention up to 4096 tokens)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workdir", default=str(ROOT / "outputs" / "parity"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import transformers

    par = load_yaml_section("export")["parity"]
    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    prompts = make_prompts(Path(args.hf) / "tokenizer.json", args.lengths or par["prompt_lengths"], work)
    ggufs = dict(x.split("=", 1) for x in args.gguf)

    over = {} if args.indexer_budget is None else {"indexer_budget": args.indexer_budget}
    extra = ["-fa", args.flash_attn]
    if args.indexer_budget is not None:
        extra += ["--override-kv", f"qwen4exp.attention.indexer.top_k=int:{args.indexer_budget}"]
    alba, _ = load_model(args.checkpoint, args.device, **over)
    alba.eval()
    hf = transformers.Qwen4MoeForCausalLM.from_pretrained(args.hf, dtype=torch.float32, attn_implementation="eager",
                                                         **over).to(args.device).eval()
    routes: dict[str, list] = {"alba": [], "hf": []}
    for mod in alba.model.modules():
        if type(mod).__name__ == "TopKRouter":
            mod.register_forward_hook(lambda m_, i_, o: routes["alba"].append(o[2].sort(-1).values))
    for name, mod in hf.named_modules():
        if name.endswith("mlp.gate"):
            mod.register_forward_hook(lambda m_, i_, o: routes["hf"].append(o[2].sort(-1).values))
    res: dict = {"device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
                 "platform": platform.platform(), "ubatch": args.ubatch, "llama_bin": args.llama_bin,
                 "cache_type": args.cache_type, "flash_attn": args.flash_attn, "indexer_budget": args.indexer_budget or alba.config.indexer_budget,
                 "thresholds": par, "prompts": {}, "summary": {}}
    for pname, p in prompts.items():
        entry: dict = {"n_tokens": None, "tokenizer_agreement": None, "gguf": {}}
        llama_out = {}
        for label, path in ggufs.items():
            llama_out[label] = run_llama(Path(args.llama_bin), Path(path), p["file"],
                                         work / f"{pname}.{label}.gguf", args.ctx, args.ubatch, args.threads,
                                         args.cache_type, extra)
        entry["llama_cmd"] = next(iter(llama_out.values()))["cmd"]
        toks = next(iter(llama_out.values()))["tokens"]
        for label, o in llama_out.items():
            if not np.array_equal(o["tokens"], toks):
                raise RuntimeError(f"{label}: llama.cpp tokenization differs between GGUF files")
        hf_ids = p["hf_ids"]
        same = sum(a == b for a, b in zip(hf_ids, toks.tolist()))
        entry["n_tokens"] = int(len(toks))
        entry["tokenizer_agreement"] = {"hf_len": len(hf_ids), "llama_len": int(len(toks)),
                                        "identical": hf_ids == toks.tolist(), "same_prefix_positions": same}
        ids = torch.from_numpy(toks).to(args.device)[None]
        routes["alba"].clear(), routes["hf"].clear()
        t0 = time.time()
        a = alba(ids)["logits"][0].float().cpu()
        ta = time.time() - t0
        t0 = time.time()
        h = hf(input_ids=ids).logits[0].float().cpu()
        th = time.time() - t0
        idc = ids[0].cpu()
        flips = [int((x != y).any(-1).sum()) for x, y in zip(routes["alba"], routes["hf"])]
        entry["loop_vs_hf"] = {**compare(h, a, idc), "seconds_alba": ta, "seconds_hf": th,
                               "moe_routing_flips_per_layer": flips,
                               "moe_routing_decisions": len(toks) * len(flips)}
        for label, o in llama_out.items():
            entry["gguf"][label] = {**compare(h, torch.from_numpy(o["logits"]), idc), "seconds": o["seconds"]}
        res["prompts"][pname] = entry
        print(pname, json.dumps({"loop_vs_hf": {k: entry["loop_vs_hf"][k] for k in ("max_abs_logit", "top1")},
                                 **{k: {kk: round(vv, 6) for kk, vv in v.items() if kk in ("max_abs_logit", "top1",
                                                                                         "ppl_rel")}
                                    for k, v in entry["gguf"].items()}}), flush=True)

    def worst(get, keys):
        vals = [get(e) for e in res["prompts"].values()]
        return {k: (min(v[k] for v in vals) if k == "top1" else max(v[k] for v in vals)) for k in keys}

    keys = ("max_abs_logit", "top1", "ppl_rel")
    lv = worst(lambda e: e["loop_vs_hf"], keys)
    res["summary"]["loop_vs_hf_f32"] = {**lv, "pass": passes(lv, par["loop_vs_hf_f32"])}
    for label in ggufs:
        w = worst(lambda e, label=label: e["gguf"][label], keys)
        thr = par["hf_vs_gguf"].get(label)
        res["summary"][label] = {**w, "pass": None if thr is None else passes(w, thr)}
    res["summary"]["tokenizer_identical_all"] = all(e["tokenizer_agreement"]["identical"]
                                                    for e in res["prompts"].values())
    res["summary"]["all_pass"] = all(v["pass"] for k, v in res["summary"].items()
                                     if isinstance(v, dict) and v.get("pass") is not None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
