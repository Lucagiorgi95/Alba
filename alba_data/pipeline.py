"""Pipeline stages. Each stage reads the previous stage's files, so a stage can be rerun on its own.

  decontam-index  benchmark n-gram index            -> <clean>/_decontam/index.npy (+ .json stats)
  clean           stream, filter, decontaminate      -> <clean>/<group>/part-*.jsonl.gz + stats.json
  dedup           exact + MinHash near-duplicates    -> <clean>/<group>/drop.json
  tokenizer       byte-level BPE on the mix          -> tokenizer.out (tokenizer.json, alba_tokenizer.json)
  tokenize        uint16 shards, train/val           -> <tokens>/{train,val}/<group>.bin|.idx.npy + manifest.json
  report          Gate G2 numbers and samples        -> <report>/data_stats.json, data_stats.md, samples.md
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import decontam
from .hashing import MinHasher
from .shards import Shard, ShardWriter
from .sources import Task, clean_file, init_worker, list_files, parquet_row_groups, stack_shard_languages

REPO = Path(__file__).resolve().parents[1]
EOS_ID = 0


# ---------------------------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------------------------
def slug(lang: str) -> str:
    return {"C++": "cpp", "C#": "csharp"}.get(lang, lang.lower())


def load(path: str | Path, **overrides) -> dict:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    cfg["_config_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    root = Path(cfg.pop("root", None) or REPO)
    cfg["paths"] = {k: str(root / v) for k, v in cfg["paths"].items()}
    tok = Path(cfg["tokenizer"]["out"])
    cfg["tokenizer"]["out"] = str(tok if tok.is_absolute() else root / tok)
    if not cfg.get("workers"):
        cfg["workers"] = os.cpu_count() or 4
    groups(cfg)                                              # validates the shares
    return cfg


def groups(cfg: dict) -> list[dict]:
    s, out = cfg["sources"], []
    for lang, share in s["stack"]["languages"].items():
        out.append({"name": f"code-{slug(lang)}", "kind": "stack", "repo": s["stack"]["repo"], "share": share,
                    "cpt": s["stack"]["chars_per_token"], "language": lang, "options": {}})
    for key, name in (("opencodeinstruct", "opencodeinstruct"), ("fineweb_edu", "fineweb-edu"),
                      ("fineweb2_ita", "fineweb2-ita")):
        c = s[key]
        opts = {k: c[k] for k in ("min_test_score", "min_int_score") if k in c}
        out.append({"name": name, "kind": key, "repo": c["repo"], "share": c["share"], "cpt": c["chars_per_token"],
                    "prefix": c.get("prefix", ""), "options": opts})
    total = sum(g["share"] for g in out)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"configs/data.yaml: shares sum to {total}, not 1")
    return out


def select(cfg: dict, names: str | None) -> list[dict]:
    gs = groups(cfg)
    if not names:
        return gs
    want = set(names.split(","))
    unknown = want - {g["name"] for g in gs}
    if unknown:
        raise ValueError(f"unknown groups {sorted(unknown)}; known: {[g['name'] for g in gs]}")
    return [g for g in gs if g["name"] in want]


def target_tokens(cfg: dict, g: dict) -> int:
    return int(round(g["share"] * cfg["total_tokens"]))


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def group_dir(cfg: dict, g: dict) -> Path:
    return Path(cfg["paths"]["clean"]) / g["name"]


def parts(d: Path) -> list[Path]:
    return sorted(d.glob("part-*.jsonl.gz"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# decontam-index
# ---------------------------------------------------------------------------------------------------------------
def index_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["clean"]) / "_decontam" / "index.npy"


def stage_decontam_index(cfg: dict) -> None:
    c = cfg["decontam"]
    problems = decontam.load_benchmarks(c)
    index, stats = decontam.build_index(problems, c["ngram"], c["max_problems"])
    decontam.save_index(index_path(cfg), index, stats)
    log(f"decontam index: {stats}")


# ---------------------------------------------------------------------------------------------------------------
# clean
# ---------------------------------------------------------------------------------------------------------------
ROW_GROUPS_PER_TASK = 64


def group_files(cfg: dict, g: dict) -> list[tuple[str, tuple[int, int] | None]]:
    """Units of work: whole Stack shards (gzip JSON lines), or slices of ROW_GROUPS_PER_TASK parquet row groups,
    so that one large parquet file is read by many processes at once."""
    if g["kind"] == "stack":
        langs = stack_shard_languages(g["repo"], Path(cfg["paths"]["clean"]) / "_stack_shards.json")
        return [(f, None) for f, lang in sorted(langs.items()) if lang == g["language"]]
    files = list_files(g["repo"], prefix=g.get("prefix", ""), suffix=".parquet")
    cache = Path(cfg["paths"]["clean"]) / f"_row_groups_{g['name']}.json"
    if cache.exists():
        n = json.loads(cache.read_text(encoding="utf-8"))
    else:
        n = parquet_row_groups(g["repo"], files)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(n, indent=1), encoding="utf-8")
    return [(f, (a, min(a + ROW_GROUPS_PER_TASK, n[f]))) for f in files
            for a in range(0, n[f], ROW_GROUPS_PER_TASK)]


def stage_clean(cfg: dict, gs: list[dict], decontaminate: bool = True) -> None:
    """Fill every group with overshoot x its target, in characters (tokens estimated with chars_per_token).
    Files are streamed in parallel; when a file runs out before its quota, the shortfall goes to the next file."""
    idx = index_path(cfg)
    if decontaminate and not idx.exists():
        raise FileNotFoundError(f"{idx} missing: run the decontam-index stage first")
    state = {}
    for g in gs:
        d = group_dir(cfg, g)
        need = int((target_tokens(cfg, g) + cfg["val_tokens_per_group"]) * g["cpt"] * cfg["overshoot"])
        st = {"g": g, "files": group_files(cfg, g), "next": 0, "need": need, "resume": [],
              "inflight": 0, "promised": 0, "stats": Counter(), "per_file": []}
        if not (d / "stats.json").exists() and (d / "stats.prev.json").exists():
            restore_previous(d)                               # a top-up was interrupted: back to the last complete state
        if (d / "stats.json").exists():
            old = json.loads((d / "stats.json").read_text(encoding="utf-8"))
            if old["counters"].get("kept_chars", 0) >= need or not old["short"] and old["need_chars"] >= need:
                log(f"clean {g['name']}: done already ({d / 'stats.json'})")
                continue
            # Top-up after a larger total_tokens: keep the finished parts, first continue the units that stopped at
            # their quota (skipping the records already read), then take the next unused units.
            st["stats"].update({k: v for k, v in old["counters"].items() if isinstance(v, int) and k != "skip"})
            st["per_file"] = old["per_file"]
            st["next"] = 1 + max(int(p.name[5:10]) for p in parts(d))
            st["resume"] = resumable(st["files"], old["per_file"])
            (d / "stats.json").replace(d / "stats.prev.json")
            (d / "drop.json").unlink(missing_ok=True)
            log(f"clean {g['name']}: topping up {st['stats']['kept_chars'] / 1e6:.0f}M -> {need / 1e6:.0f}M chars")
        else:
            for p in parts(d):                                # leftovers of an interrupted run
                p.unlink()
        state[g["name"]] = st
    if not state:
        return
    results: list[dict] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(cfg["workers"], initializer=init_worker,
                  initargs=(str(idx) if decontaminate else "", cfg["decontam"]["ngram"])) as pool:

        def submit(s: dict, cap: int) -> bool:
            g = s["g"]
            if s["resume"]:
                i, skip = s["resume"].pop(0)
                name = f"part-{i:05d}-{skip:09d}.jsonl.gz"
            elif s["next"] < len(s["files"]):
                i, skip = s["next"], 0
                s["next"] += 1
                name = f"part-{i:05d}.jsonl.gz"
            else:
                return False
            s["inflight"] += 1
            s["promised"] += cap
            f, rg = s["files"][i]
            t = Task(group=g["name"], kind=g["kind"], repo=g["repo"], file=f, cap_chars=cap,
                     out=str(group_dir(cfg, g) / name), language=g.get("language", ""),
                     options=g["options"], row_groups=rg, skip=skip)
            pool.apply_async(clean_file, (t,), callback=results.append,
                             error_callback=lambda e, f=t.file: results.append({"error": repr(e), "file": f}))
            return True

        per_group = max(1, cfg["workers"] // len(state))
        for s in state.values():
            missing = s["need"] - s["stats"]["kept_chars"]
            k = max(1, min(per_group, len(s["files"]) - s["next"] + len(s["resume"])))
            for _ in range(k):
                submit(s, math.ceil(missing / k))
            if s["inflight"] == 0:
                _finish_group(cfg, s)
        last = time.time()
        while any(s["inflight"] for s in state.values()):
            if not results:
                if time.time() - last > 3600:                # a crashed worker loses its task: Pool never says so
                    raise RuntimeError("clean: no file finished for an hour; a worker probably died (see the log)")
                time.sleep(0.2)
                continue
            last = time.time()
            r = results.pop(0)
            if "error" in r:
                raise RuntimeError(f"clean failed on {r['file']}: {r['error']}")
            s = state[r["group"]]
            s["inflight"] -= 1
            s["promised"] -= r.pop("cap_chars")
            s["per_file"].append(r)
            s["stats"].update({k: v for k, v in r.items() if isinstance(v, int) and k != "skip"})
            # Whatever is neither written nor promised to a running task goes to the next file.
            missing = s["need"] - s["stats"]["kept_chars"] - s["promised"]
            if missing > 0:
                submit(s, missing)
            if s["inflight"] == 0:
                _finish_group(cfg, s)
    log("clean: all groups done")


def restore_previous(d: Path) -> None:
    """Undo an interrupted top-up: stats.prev.json becomes stats.json again, and the parts it does not list (the
    unfinished output of the top-up) are deleted."""
    prev = json.loads((d / "stats.prev.json").read_text(encoding="utf-8"))
    if all("part" in r for r in prev["per_file"]):
        removed = [p.name for p in parts(d) if p.name not in {r["part"] for r in prev["per_file"]}]
    else:                                                 # stats written before parts were named: compare times
        t = (d / "stats.prev.json").stat().st_mtime
        removed = [p.name for p in parts(d) if p.stat().st_mtime > t]
    for name in removed:
        (d / name).unlink()
    (d / "stats.prev.json").replace(d / "stats.json")
    log(f"clean {prev['group']}: interrupted top-up undone ({len(removed)} unfinished parts removed)")


def resumable(files: list, per_file: list[dict]) -> list[tuple[int, int]]:
    """(unit index, records already read) of the units whose last pass stopped at its quota, in unit order."""
    passes: dict[tuple, list[dict]] = {}
    for r in per_file:
        passes.setdefault((r["file"], tuple(r.get("row_groups") or ())), []).append(r)
    out = []
    for i, (f, rg) in enumerate(files):
        ps = sorted(passes.get((f, tuple(rg or ())), []), key=lambda r: r.get("skip", 0))
        if ps and ps[-1].get("stopped_at_quota"):
            out.append((i, sum(r["read"] for r in ps)))
    return out


def _finish_group(cfg: dict, s: dict) -> None:
    g, st = s["g"], s["stats"]
    st.pop("stopped_at_quota", None)
    out = {"group": g["name"], "kind": g["kind"], "repo": g["repo"], "target_tokens": target_tokens(cfg, g),
           "need_chars": s["need"], "files_used": len(s["per_file"]), "files_available": len(s["files"]),
           "short": st["kept_chars"] < s["need"], "counters": dict(st),
           "per_file": sorted(s["per_file"], key=lambda r: r["file"])}
    d = group_dir(cfg, g)
    d.mkdir(parents=True, exist_ok=True)
    (d / "stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (d / "stats.prev.json").unlink(missing_ok=True)
    flag = "  SHORT: source exhausted" if out["short"] else ""
    log(f"clean {g['name']}: kept {st['kept']} docs, {st['kept_chars'] / 1e6:.1f}M chars "
        f"of {s['need'] / 1e6:.1f}M needed, {len(s['per_file'])} files{flag}")


# ---------------------------------------------------------------------------------------------------------------
# dedup
# ---------------------------------------------------------------------------------------------------------------
_HASHER: MinHasher | None = None


def _init_hasher(num_perm: int, shingle: int, max_shingles: int, seed: int) -> None:
    global _HASHER
    _HASHER = MinHasher(num_perm, shingle, max_shingles, seed)


def _norm_hash(text: str) -> bytes:
    return hashlib.blake2b(" ".join(text.split()).encode(), digest_size=16).digest()


def _signatures(path: str) -> tuple[str, list[bytes], np.ndarray]:
    exact, sigs = [], []
    for r in read_jsonl(Path(path)):
        exact.append(_norm_hash(r["text"]))
        sigs.append(_HASHER.signature(r["text"]))
    return path, exact, (np.stack(sigs) if sigs else np.zeros((0, _HASHER.num_perm), np.uint32))


def stage_dedup(cfg: dict, gs: list[dict]) -> None:
    """Exact duplicates (whitespace-normalized) across all groups, near duplicates (MinHash LSH) within a group.
    The first occurrence in file order is kept; the others are listed in drop.json, read by the later stages."""
    c = cfg["dedup"]
    seen_exact: set[bytes] = set()
    ctx = mp.get_context("spawn")
    with ctx.Pool(cfg["workers"], initializer=_init_hasher,
                  initargs=(c["num_perm"], c["shingle"], c["max_shingles"], cfg["seed"])) as pool:
        for g in gs:
            d = group_dir(cfg, g)
            ps = parts(d)
            if not (d / "stats.json").exists():
                raise FileNotFoundError(f"{d}: run the clean stage first")
            res = {p: (e, s) for p, e, s in pool.imap_unordered(_signatures, [str(x) for x in ps])}
            order = [(str(p), i) for p in ps for i in range(len(res[str(p)][0]))]
            exact = [h for p in ps for h in res[str(p)][0]]
            sigs = np.concatenate([res[str(p)][1] for p in ps]) if ps else np.zeros((0, c["num_perm"]), np.uint32)
            drop = np.zeros(len(order), dtype=bool)
            n_exact = 0
            for i, h in enumerate(exact):
                if h in seen_exact:
                    drop[i] = True
                    n_exact += 1
                else:
                    seen_exact.add(h)
            rows = c["num_perm"] // c["bands"]
            near = np.zeros(len(order), dtype=bool)
            tiny = (sigs == np.iinfo(np.uint32).max).all(axis=1)      # fewer words than one shingle
            for b in range(c["bands"]):
                first: dict[bytes, int] = {}
                band = np.ascontiguousarray(sigs[:, b * rows:(b + 1) * rows])
                for i in range(len(order)):
                    if drop[i] or tiny[i]:
                        continue
                    k = band[i].tobytes()
                    if k in first:
                        near[i] = True
                    else:
                        first[k] = i
            drop |= near
            out: dict[str, list[int]] = {}
            for (p, i), dr in zip(order, drop):
                if dr:
                    out.setdefault(Path(p).name, []).append(i)
            stats = {"docs": len(order), "exact_duplicates": n_exact, "near_duplicates": int(near.sum()),
                     "kept": int(len(order) - drop.sum()), "drop": out}
            (d / "drop.json").write_text(json.dumps(stats), encoding="utf-8")
            log(f"dedup {g['name']}: {len(order)} docs, {n_exact} exact and {int(near.sum())} near duplicates")


def kept_docs(cfg: dict, g: dict, shuffle_seed: int | None = None):
    """Documents of a group after dedup. With a seed, parts are visited in a random order and shuffled inside."""
    d = group_dir(cfg, g)
    dropf = d / "drop.json"
    if not dropf.exists():
        raise FileNotFoundError(f"{dropf} missing: run the dedup stage first")
    drop = {k: set(v) for k, v in json.loads(dropf.read_text(encoding="utf-8"))["drop"].items()}
    ps = parts(d)
    rng = None
    if shuffle_seed is not None:
        rng = np.random.default_rng([shuffle_seed, zlib.crc32(g["name"].encode())])
        ps = [ps[i] for i in rng.permutation(len(ps))]
    for p in ps:
        dr = drop.get(p.name, set())
        docs = [r for i, r in enumerate(read_jsonl(p)) if i not in dr]
        if rng is not None:
            docs = [docs[i] for i in rng.permutation(len(docs))]
        yield from docs


# ---------------------------------------------------------------------------------------------------------------
# tokenizer
# ---------------------------------------------------------------------------------------------------------------
def _train_tokenizer_module():
    sys.path.insert(0, str(REPO / "tokenizer"))
    import train_tokenizer  # noqa: E402

    return train_tokenizer


def stage_tokenizer(cfg: dict, gs: list[dict]) -> None:
    tt = _train_tokenizer_module()
    c = cfg["tokenizer"]
    quota = {g["name"]: int(g["share"] * c["sample_chars"]) for g in gs}
    used = Counter()

    def texts():
        for g in gs:
            for r in kept_docs(cfg, g, shuffle_seed=cfg["seed"] + 1):
                if used[g["name"]] >= quota[g["name"]]:
                    break
                used[g["name"]] += len(r["text"])
                yield r["text"]

    t0 = time.time()
    tok = tt.train(texts(), c["vocab_size"])
    meta = {"vocab_size": tok.get_vocab_size(), "sample_chars": dict(used), "config_sha256": cfg["_config_sha256"],
            "commit": git_commit(), "seconds": round(time.time() - t0, 1),
            "inputs": "alba_data tokenizer stage (configs/data.yaml mix)"}
    tt.save(tok, Path(c["out"]), meta)
    log(f"tokenizer: {tok.get_vocab_size()} tokens from {sum(used.values()) / 1e6:.0f}M chars -> {c['out']}")


# ---------------------------------------------------------------------------------------------------------------
# tokenize
# ---------------------------------------------------------------------------------------------------------------
def load_tokenizer(cfg: dict):
    from tokenizers import Tokenizer

    path = Path(cfg["tokenizer"]["out"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    assert tok.token_to_id("<|endoftext|>") == EOS_ID, "EOS must be id 0 (PLE reset and packing rely on it)"
    assert tok.get_vocab_size() <= 65536, "uint16 shards"
    return tok, hashlib.sha256(path.read_bytes()).hexdigest()


def stage_tokenize(cfg: dict, gs: list[dict], batch: int = 512) -> None:
    tok, tok_sha = load_tokenizer(cfg)
    root = Path(cfg["paths"]["tokens"])
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"groups": {}}
    for g in gs:
        want_train, want_val = target_tokens(cfg, g), cfg["val_tokens_per_group"]
        st = Counter()
        with ShardWriter(root / "val" / g["name"]) as val, ShardWriter(root / "train" / g["name"]) as train:
            buf = []

            def flush():
                for r, enc in zip(buf, tok.encode_batch([r["text"] for r in buf], add_special_tokens=False)):
                    w = val if val.tokens < want_val else train
                    if w is train and train.tokens >= want_train:
                        break
                    ids = enc.ids + [EOS_ID]
                    w.add(ids)
                    st["chars_" + ("val" if w is val else "train")] += len(r["text"])
                    st["words_" + ("val" if w is val else "train")] += len(r["text"].split())
                buf.clear()

            for r in kept_docs(cfg, g, shuffle_seed=cfg["seed"]):
                buf.append(r)
                if len(buf) == batch:
                    flush()
                    if train.tokens >= want_train:
                        break
            if buf and train.tokens < want_train:
                flush()
            info = {"train_tokens": train.tokens, "train_docs": train.docs, "val_tokens": val.tokens,
                    "val_docs": val.docs, "target_tokens": want_train, "short": train.tokens < want_train,
                    "chars_per_token": round(st["chars_train"] / max(1, train.tokens - train.docs), 3),
                    "tokens_per_word": round((train.tokens - train.docs) / max(1, st["words_train"]), 3),
                    "share": g["share"], "kind": g["kind"], "repo": g["repo"]}
        manifest["groups"][g["name"]] = info
        flag = "  SHORT" if info["short"] else ""
        log(f"tokenize {g['name']}: {info['train_tokens'] / 1e6:.1f}M train tokens "
            f"({info['chars_per_token']} chars/token), {info['val_tokens'] / 1e6:.2f}M val{flag}")
    manifest.update({"tokenizer_sha256": tok_sha, "tokenizer": cfg["tokenizer"]["out"], "eos_id": EOS_ID,
                     "dtype": "uint16", "config_sha256": cfg["_config_sha256"], "commit": git_commit(),
                     "seed": cfg["seed"], "total_tokens_target": cfg["total_tokens"]})
    root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------------------
def stage_report(cfg: dict, gs: list[dict], samples_per_group: int = 2, sample_chars: int = 600) -> None:
    tok, _ = load_tokenizer(cfg)
    root = Path(cfg["paths"]["tokens"])
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    out_dir = Path(cfg["paths"]["report"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, samples = [], ["# Campioni dei dati (Gate G2)\n"]
    for g in gs:
        d = group_dir(cfg, g)
        cs = json.loads((d / "stats.json").read_text(encoding="utf-8"))
        dd = json.loads((d / "drop.json").read_text(encoding="utf-8"))
        m = manifest["groups"].get(g["name"], {})
        counters = cs["counters"]
        reasons = {k: v for k, v in counters.items() if k not in ("read", "kept", "kept_chars", "skip")}
        rows.append({"group": g["name"], "share": g["share"], "read": counters.get("read", 0),
                     "kept_after_filters": counters.get("kept", 0), "drop_reasons": reasons,
                     "benchmark_overlap": counters.get("benchmark_overlap", 0),
                     "exact_duplicates": dd["exact_duplicates"], "near_duplicates": dd["near_duplicates"],
                     "files_used": cs["files_used"], **m})
        val = Shard(root / "val" / g["name"])
        samples.append(f"\n## {g['name']}\n")
        for i in range(min(samples_per_group, len(val))):
            text = tok.decode(val.doc(i)[:-1].tolist(), skip_special_tokens=False)
            samples.append(f"\n```text\n{text[:sample_chars]}\n```\n")
    idx_stats = json.loads(index_path(cfg).with_suffix(".json").read_text(encoding="utf-8")) \
        if index_path(cfg).with_suffix(".json").exists() else {}
    summary = {"groups": rows, "decontam_index": idx_stats, "tokenizer_sha256": manifest.get("tokenizer_sha256"),
               "commit": git_commit(), "config_sha256": cfg["_config_sha256"],
               "train_tokens_total": sum(r.get("train_tokens", 0) for r in rows)}
    (out_dir / "data_stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out_dir / "samples.md").write_text("".join(samples), encoding="utf-8")
    lines = ["| Gruppo | Quota | Token train | Quota reale | Caratteri/token | Token/parola | Letti | Tenuti dopo i "
             "filtri | Sovrapposti ai benchmark | Duplicati esatti | Quasi duplicati |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    tot = max(1, summary["train_tokens_total"])
    for r in rows:
        lines.append(f"| {r['group']} | {r['share']:.0%} | {r.get('train_tokens', 0) / 1e6:.1f}M | "
                     f"{r.get('train_tokens', 0) / tot:.1%} | {r.get('chars_per_token', '')} | "
                     f"{r.get('tokens_per_word', '')} | {r['read']} | {r['kept_after_filters']} | "
                     f"{r['benchmark_overlap']} | {r['exact_duplicates']} | {r['near_duplicates']} |")
    (out_dir / "data_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"report: {out_dir}")
