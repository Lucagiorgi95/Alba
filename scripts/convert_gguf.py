"""llama.cpp's convert_hf_to_gguf.py (pinned submodule) plus one runtime registration: the Alba tokenizer.

The converter identifies the BPE pre-tokenizer by hashing the tokens of a probe string, and only knows
published tokenizers. Instead of editing the submodule, an unrecognised hash is accepted as `qwen35` iff
tokenizer.json really uses the Qwen3.5 split regex (llama.cpp re-implements the pre-tokenizer from that
name, not from the hash). Every other argument goes to the converter unchanged, e.g.:

    python scripts/convert_gguf.py outputs/hf/alba --outfile outputs/gguf/alba-f32.gguf --outtype f32 --no-mtp
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA = ROOT / "third_party" / "llama.cpp"
sys.path.insert(0, str(LLAMA))
sys.path.insert(1, str(LLAMA / "gguf-py"))
sys.path.insert(0, str(ROOT / "tokenizer"))

import convert_hf_to_gguf  # noqa: E402
from conversion import base  # noqa: E402
from train_tokenizer import QWEN35_PRETOKENIZER_REGEX  # noqa: E402

logger = logging.getLogger("alba-convert")
_orig = base.TextModel.get_vocab_base_pre


def _split_regexes(tokenizer_json: dict) -> list[str]:
    pre = tokenizer_json.get("pre_tokenizer") or {}
    items = pre.get("pretokenizers", [pre])
    return [p["pattern"]["Regex"] for p in items if p.get("type") == "Split" and "Regex" in p.get("pattern", {})]


def get_vocab_base_pre(self, tokenizer) -> str:
    try:
        return _orig(self, tokenizer)
    except NotImplementedError:
        path = Path(self.dir_model) / "tokenizer.json"
        tj = json.loads(path.read_text(encoding="utf-8"))
        if _split_regexes(tj) == [QWEN35_PRETOKENIZER_REGEX] and not tj.get("model", {}).get("ignore_merges"):
            logger.warning("Alba tokenizer: unknown hash, Qwen3.5 split regex verified -> tokenizer.ggml.pre = qwen35")
            return "qwen35"
        raise


base.TextModel.get_vocab_base_pre = get_vocab_base_pre

if __name__ == "__main__":
    convert_hf_to_gguf.main()
