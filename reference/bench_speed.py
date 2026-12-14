"""CPU speed/memory of the full Alba-150M reference config (fp32, pure-PyTorch kernels).
Indicative only: the real training uses Triton/CUDA kernels (FLA for GDN, block-sparse attention)."""
import json
import time

try:
    import resource                      # Linux / macOS
except ImportError:                      # Windows
    resource = None

import torch

from alba_ref import AlbaConfig, AlbaForCausalLM

torch.manual_seed(0)
torch.set_num_threads(2)
cfg = AlbaConfig(moe_intermediate_size=288, shared_expert_intermediate_size=288, ngram_vocab_size_base=33000)
model = AlbaForCausalLM(cfg).eval()
def rss():
    """Peak resident memory in MB (Linux/macOS), current RSS with psutil on Windows, else None."""
    if resource is not None:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return None


fmt = lambda v: None if v is None else round(v)
res = {"threads": torch.get_num_threads(), "rss_after_build_MB": fmt(rss())}

with torch.no_grad():
    model(torch.randint(1, cfg.vocab_size, (1, 64)), num_loops=1)            # warm-up
    T = 512
    ids = torch.randint(1, cfg.vocab_size, (1, T))
    fwd = {}
    for R in (1, 2, 3, 4):
        t0 = time.perf_counter()
        model(ids, num_loops=R)
        dt = time.perf_counter() - t0
        fwd[f"R={R}"] = {"seconds": round(dt, 2), "tokens_per_s": round(T / dt, 1)}
    res["prefill_T512_B1"] = fwd
res["rss_after_forward_MB"] = fmt(rss())

model.train()
T = 256
ids = torch.randint(1, cfg.vocab_size, (1, T))
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
times = []
for _ in range(2):
    t0 = time.perf_counter()
    out = model(ids, labels=ids)
    out["loss"].backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    times.append(time.perf_counter() - t0)
res["train_step_T256_B1_R3"] = {"seconds": round(min(times), 2), "tokens_per_s": round(T / min(times), 1),
                                "lm_loss_at_init": round(float(out["lm_loss"].detach()), 3),
                                "ln_vocab": round(float(torch.log(torch.tensor(cfg.vocab_size * 1.0))), 3)}
res["rss_peak_MB"] = fmt(rss())
print(json.dumps(res, indent=1))
