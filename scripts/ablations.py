"""Phase 3 ablations on the proxy model: run the suite of configs/ablations.yaml, then tabulate it (Gate G3).

    python scripts/ablations.py run [--only base,r1] [--dry-run]
    python scripts/ablations.py summary            # -> reports/g3/ablations.{md,json}

Each run is `python -m alba.train` with the shared overrides; an interrupted run resumes from its checkpoint and a
finished one (final checkpoint present) is skipped. Training FLOPs per token are estimated as 6 x the parameters
touched per token (top-k experts, the loop counted R times, PLE once, the tied LM head), without attention's
quadratic term: the equal-compute runs use that ratio.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from alba.config import load_config  # noqa: E402
from alba.modeling import AlbaForCausalLM, param_report  # noqa: E402


def model_overrides(cfg: dict, run: dict) -> dict:
    return {**cfg["proxy"], **run.get("model", {})}


def flops_per_token(overrides: dict) -> float:
    m = AlbaForCausalLM(load_config(ROOT / "configs" / "alba-150m.yaml", eos_token_id=0, **overrides))
    c, b = m.config, param_report(m)["buckets"]
    looped = sum(v for k, v in b.items() if k not in ("mtp", "embedding (tied)", "ple_table", "ple_proj",
                                                      "moe_routed_experts"))
    looped += b.get("moe_routed_experts", 0) * c.num_experts_per_tok / c.num_experts
    once = b.get("ple_proj", 0) + b.get("embedding (tied)", 0)          # the LM head is a matmul per token
    mtp = 0.0
    if m.mtp is not None:
        mtp = sum(p.numel() for n, p in m.mtp.named_parameters() if "experts." not in n or "shared" in n)
        mtp += sum(p.numel() for n, p in m.mtp.named_parameters()
                   if "experts." in n and "shared" not in n) * c.num_experts_per_tok / c.num_experts
        mtp += b.get("embedding (tied)", 0)                              # its own head pass
    return 6.0 * (looped * c.num_loops + once + mtp)


def plan(cfg: dict) -> list[dict]:
    by_name = {r["name"]: r for r in cfg["runs"]}
    out = []
    for r in cfg["runs"]:
        ov = model_overrides(cfg, r)
        tokens = int(cfg["tokens"])
        f = flops_per_token(ov)
        if "equal_compute_with" in r:
            tokens = int(tokens * flops_per_token(model_overrides(cfg, by_name[r["equal_compute_with"]])) / f)
        for s in r["seeds"]:
            out.append({"name": r["name"], "run": f"{r['name']}-s{s}", "seed": s, "model": ov, "tokens": tokens,
                        "flops_per_token": f})
    return out


def run_dir(cfg: dict, run: str) -> Path:
    return ROOT / cfg["out_dir"] / run


def cmd_run(cfg: dict, only: set[str] | None, dry: bool) -> None:
    for p in plan(cfg):
        if only and p["name"] not in only:
            continue
        ck = run_dir(cfg, p["run"]) / "ckpt"
        if any(ck.glob("milestone_*.pt")):
            print(f"{p['run']}: done already", flush=True)
            continue
        sets = {**cfg["train"], "run_name": p["run"], "out_dir": cfg["out_dir"], "seed": p["seed"],
                "max_tokens": p["tokens"], "model_overrides": p["model"]}
        argv = [sys.executable, "-m", "alba.train", "--config", cfg["base_config"]]
        for k, v in sets.items():
            argv += ["--set", f"{k}={json.dumps(v)}"]
        print(f"{p['run']}: {p['tokens'] / 1e6:.0f}M tokens, {p['flops_per_token'] / 1e6:.1f} MFLOP/token", flush=True)
        if not dry:
            subprocess.run(argv, cwd=ROOT, check=True)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def cmd_summary(cfg: dict) -> None:
    rows = []
    for p in plan(cfg):
        d = run_dir(cfg, p["run"])
        ev, tr = read_jsonl(d / "eval.jsonl"), read_jsonl(d / "train.jsonl")
        if not ev:
            continue
        last = ev[-1]
        code = [v for k, v in last.items() if k.startswith("code-") or k == "opencodeinstruct"]
        text = [v for k, v in last.items() if k in ("fineweb-edu", "fineweb2-ita")]
        meta = read_jsonl(d / "runs.jsonl")
        speeds = [r["tok_per_s"] for r in tr[1:]] or [0]
        rows.append({"run": p["run"], "name": p["name"], "seed": p["seed"], "tokens": last["tokens"],
                     "planned_tokens": p["tokens"], "val_loss": last["_all"],
                     "val_code": statistics.mean(code) if code else None,
                     "val_text": statistics.mean(text) if text else None,
                     "pflops": p["flops_per_token"] * last["tokens"] / 1e15, "tok_per_s": statistics.median(speeds),
                     "commit": meta[0]["commit"] if meta else "?"})
    out = ROOT / "reports" / "g3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablations.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["name"], []).append(r)
    lines = ["| variante | seed | token | PFLOP | val loss | val codice | val testo | token/s |",
             "|---|---|---|---|---|---|---|---|"]
    for name, rs in groups.items():
        v = [r["val_loss"] for r in rs]
        sd = f" ± {statistics.stdev(v):.4f}" if len(v) > 1 else ""
        lines.append(f"| {name} | {','.join(str(r['seed']) for r in rs)} | {rs[0]['tokens'] / 1e6:.0f}M | "
                     f"{rs[0]['pflops']:.0f} | {statistics.mean(v):.4f}{sd} | "
                     f"{statistics.mean(r['val_code'] for r in rs):.4f} | "
                     f"{statistics.mean(r['val_text'] for r in rs):.4f} | {statistics.mean(r['tok_per_s'] for r in rs):.0f} |")
    (out / "ablations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summary", "plan"])
    ap.add_argument("--config", default="configs/ablations.yaml")
    ap.add_argument("--only", help="comma-separated run names")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text(encoding="utf-8"))
    if a.cmd == "plan":
        for p in plan(cfg):
            print(json.dumps({k: v for k, v in p.items() if k != "model"}))
    elif a.cmd == "run":
        cmd_run(cfg, set(a.only.split(",")) if a.only else None, a.dry_run)
    else:
        cmd_summary(cfg)


if __name__ == "__main__":
    main()
