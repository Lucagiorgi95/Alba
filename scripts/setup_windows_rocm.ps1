# Environment of Gate G0 (reports/00_ambiente.md): Windows 10/11 + AMD RDNA2 GPU (gfx103X, e.g. RX 6700).
# Run from the repo root:  powershell -ExecutionPolicy Bypass -File scripts\setup_windows_rocm.ps1
# Creates .venv with ROCm PyTorch (AMD TheRock nightly wheels), transformers, gguf-py from the pinned
# llama.cpp submodule, and downloads the matching prebuilt llama.cpp binaries (CPU and Vulkan).
# Other GPU families: replace gfx103X-dgpu with your family (gfx110X-all, gfx120X-all, ...).

$ErrorActionPreference = 'Stop'

$PyVersion    = '3.12'
$RocmIndex    = 'https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/'
$TorchVersion = '2.13.0a0+rocm7.13.0a20260421'
$LlamaBuild   = 'b13267'          # commit fe1563f36b91a9c99b99e1a347e43edde8e5f880, same as the submodule
$LlamaAssets  = @{
    'llama-b13267-bin-win-cpu-x64.zip'    = 'd1ece60cfb215e689e3e75bbfafd9e12f32a063d293e1a8b319710325bc30d01'
    'llama-b13267-bin-win-vulkan-x64.zip' = 'c07a71bc3bfd1c7a62aa722c28ca2ee8dae03c10e4435b5590739302065d0800'
}

git submodule update --init --depth 1 third_party/llama.cpp

if (-not (Test-Path .venv)) { py -$PyVersion -m venv .venv }
$py = '.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
& $py -m pip install --index-url $RocmIndex "torch==$TorchVersion"
& $py -m pip install "transformers==5.27.1" "safetensors>=0.6" "pyyaml>=6.0" "numpy>=2.2" "einops>=0.8" `
    "pytest>=8" "psutil>=5.9" "sentencepiece>=0.1.98,<0.3.0" "protobuf>=4.21.0,<5.0.0" tqdm requests
# llama.cpp pins torch 2.11 CPU and transformers 4.57.6 for the converter: keep ours, install gguf-py alone.
& $py -m pip install --no-deps -e third_party/llama.cpp/gguf-py

$bin = "third_party\bin\$LlamaBuild"
New-Item -ItemType Directory -Force "$bin\dl" | Out-Null
foreach ($name in $LlamaAssets.Keys) {
    $zip = "$bin\dl\$name"
    if (-not (Test-Path $zip)) {
        Invoke-WebRequest "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaBuild/$name" -OutFile $zip
    }
    $hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
    if ($hash -ne $LlamaAssets[$name]) { throw "SHA256 mismatch for $name" }
    $flavour = if ($name -match 'vulkan') { 'vulkan' } else { 'cpu' }
    Expand-Archive $zip -DestinationPath "$bin\$flavour" -Force
}

& $py -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
& "$bin\cpu\llama-cli.exe" --version
