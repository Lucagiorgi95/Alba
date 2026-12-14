"""Training-model checkpoints: config + weights (+ optional training state) in one torch file."""
from __future__ import annotations

import os
from typing import Any

import torch

from .config import AlbaConfig
from .modeling import AlbaForCausalLM


def save_model(model: AlbaForCausalLM, path: str | os.PathLike, extra: dict[str, Any] | None = None) -> None:
    payload = {"format": "alba-v1", "config": model.config.to_dict(),
               "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
    if extra:
        payload.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(payload, path)


def load_model(path: str | os.PathLike, device: str = "cpu", **config_overrides: Any) -> tuple[AlbaForCausalLM, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "alba-v1":
        raise ValueError(f"{path}: not an Alba checkpoint")
    cfg = AlbaConfig(**{**payload["config"], **config_overrides})
    model = AlbaForCausalLM(cfg)
    model.load_state_dict(payload["model"])
    return model.to(device), payload
