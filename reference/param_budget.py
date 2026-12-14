"""Parameter budget of Alba-150M (configs/alba-150m.yaml), or of a variant passed as key=value.

    python reference/param_budget.py
    python reference/param_budget.py num_loops=2 num_experts=20
"""
import dataclasses
import json
import sys
from pathlib import Path

import torch

from alba_ref import AlbaConfig, AlbaForCausalLM, param_report

CFG = Path(__file__).resolve().parent.parent / "configs" / "alba-150m.yaml"


def parse(cfg, arg):
    k, v = arg.split("=", 1)
    t = {f.name: f.type for f in dataclasses.fields(AlbaConfig)}[k]
    if "bool" in str(t):
        return k, v.lower() in ("1", "true", "yes")
    if "float" in str(t):
        return k, float(v)
    if "tuple" in str(t):
        return k, tuple(int(x) for x in v.split(",") if x)
    if "str" in str(t):
        return k, v
    return k, int(v)


overrides = dict(parse(AlbaConfig, a) for a in sys.argv[1:])
try:
    from alba_ref import load_config
    cfg = load_config(CFG, **overrides)
    source = str(CFG.name)
except ImportError:
    cfg = AlbaConfig(**overrides)
    source = "default del riferimento (PyYAML non installato)"
with torch.device("meta"):
    model = AlbaForCausalLM(cfg)
rep = param_report(model)
out = {"config": source, "overrides": overrides}
out.update({k: (round(v / 1e6, 3) if isinstance(v, (int, float)) else {kk: round(vv / 1e6, 3) for kk, vv in v.items()})
            for k, v in rep.items()})
print(json.dumps(out, indent=1))
