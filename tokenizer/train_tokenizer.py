"""Byte-level BPE tokenizer with the Qwen3.5 pre-tokenizer (llama.cpp pre-type `qwen35`).

    python tokenizer/train_tokenizer.py --out tokenizer/alba --vocab-size 32768 --input data/tok/*.txt

Special tokens take the first ids: <|endoftext|> = 0 (EOS, also the PLE n-gram reset), <|im_start|> = 1,
<|im_end|> = 2. The output directory holds tokenizer.json, tokenizer_config.json (ChatML template) and
alba_tokenizer.json (provenance: inputs, sizes, sha256).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

# Qwen3.5 tokenizer.json pre-tokenizer regex, as quoted in llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN35)
QWEN35_PRETOKENIZER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
EOS = "<|endoftext|>"
CHATML_TEMPLATE = (
    "{%- for message in messages %}{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + "
    "'<|im_end|>' + '\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"
)


def build_tokenizer():
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

    tok = Tokenizer(models.BPE(unk_token=None, fuse_unk=False, byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN35_PRETOKENIZER_REGEX), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    return tok


def train(texts: Iterable[str], vocab_size: int, min_frequency: int = 2):
    from tokenizers import pre_tokenizers, trainers

    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def save(tok, out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_dir / "tokenizer.json"))
    cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 8192,
        "eos_token": EOS,
        "pad_token": EOS,
        "bos_token": None,
        "unk_token": None,
        "add_bos_token": False,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "chat_template": CHATML_TEMPLATE,
        "additional_special_tokens": SPECIAL_TOKENS[1:],
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    ids = {t: tok.token_to_id(t) for t in SPECIAL_TOKENS}
    meta = {**meta, "vocab_size": tok.get_vocab_size(), "special_token_ids": ids,
            "pre_tokenizer_regex": QWEN35_PRETOKENIZER_REGEX}
    (out_dir / "alba_tokenizer.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")


def _iter_files(paths: list[str]) -> Iterator[str]:
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            yield f.read()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="text files or glob patterns (recursive **)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--min-frequency", type=int, default=2)
    args = ap.parse_args()
    files = sorted({f for pat in args.input for f in glob.glob(pat, recursive=True) if Path(f).is_file()})
    if not files:
        raise SystemExit("no input files")
    h = hashlib.sha256()
    total = 0
    for f in files:
        b = Path(f).read_bytes()
        h.update(b)
        total += len(b)
    tok = train(_iter_files(files), args.vocab_size, args.min_frequency)
    save(tok, Path(args.out), {"inputs": len(files), "input_bytes": total, "inputs_sha256": h.hexdigest(),
                               "requested_vocab_size": args.vocab_size})
    print(json.dumps({"files": len(files), "bytes": total, "vocab": tok.get_vocab_size(),
                      "eos_id": tok.token_to_id(EOS)}))


if __name__ == "__main__":
    main()
