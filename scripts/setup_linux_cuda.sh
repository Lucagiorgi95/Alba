#!/usr/bin/env bash
# Training machine setup: Linux + NVIDIA GPU (e.g. a rented vast.ai RTX 4090 with the PyTorch template).
# Run from the repository root:   bash scripts/setup_linux_cuda.sh
# It reuses the image's PyTorch when it sees the GPU, otherwise installs the CUDA 12.8 wheels, then installs
# Alba with the dev and flash-linear-attention extras and prints an environment check (JSON).
# Disposable machine: no virtualenv, everything goes into the image's Python. No credentials are needed.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: this script needs an NVIDIA GPU" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

PY=${PYTHON:-python3}
"$PY" -m pip install --quiet --upgrade pip
if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "PyTorch with CUDA not found: installing the cu128 wheels"
    "$PY" -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
fi
"$PY" -m pip install --quiet -e ".[dev,fla,data]"

"$PY" - <<'EOF'
import json, platform, torch, transformers
info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "capability": ".".join(map(str, torch.cuda.get_device_capability())),
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
        "bf16": torch.cuda.is_bf16_supported(), "transformers": transformers.__version__}
try:
    import triton
    info["triton"] = triton.__version__
except ImportError:
    info["triton"] = None
try:
    import fla
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
    info["fla"] = getattr(fla, "__version__", "ok")
except Exception as e:  # the GDN Triton kernels are the reason for this machine: report, do not hide
    info["fla"] = f"ERROR: {e}"
try:
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4, 256, 128, device="cuda", dtype=torch.bfloat16)
    torch._grouped_mm(x, w.transpose(-2, -1), offs=torch.tensor([16, 32, 48, 64], device="cuda", dtype=torch.int32))
    info["grouped_mm_bf16"] = True
except Exception as e:
    info["grouped_mm_bf16"] = f"no ({str(e).splitlines()[0][:120]})"
print(json.dumps(info, indent=1))
EOF

cat <<'EOF'

Next:
  ALBA_TEST_DEVICE=cuda python3 -m pytest tests -q
  python3 scripts/bench_train.py --seq 4096 --batch 1 --dtype bf16 --checkpointing --peak-tflops 165
  python3 scripts/bench_train.py --seq 2048 --batch 8 --dtype bf16 --checkpointing --peak-tflops 165
EOF
