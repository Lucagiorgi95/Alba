# Gate G0 — Setup e audit dell'ambiente — 14 dicembre 2026

Commit delle misure: `29a950d` (script `scripts/bench_env.py`). Config: `configs/alba-150m.yaml`
(R = 3, modello di riferimento `reference/alba_ref.py`). Seed 0. Token visti: nessuno (input casuali).
Hardware: questo PC, descritto sotto. Durata della fase: circa 1,5 ore. Dati grezzi in `reports/g0/*.json`.

## Hardware

| Voce | Valore | Come l'ho misurato |
| --- | --- | --- |
| CPU | AMD Ryzen 5 3600, 6 core / 12 thread | `Win32_Processor` |
| RAM | 15,9 GB | `Win32_ComputerSystem` |
| GPU | AMD Radeon RX 6700, RDNA2 `gfx1031`, 18 CU, 10 GB (9,98 GiB visti da PyTorch) | registro `qwMemorySize`, `torch.cuda.get_device_properties` |
| GPU NVIDIA / CUDA | assente | `nvidia-smi` non trovato |
| Disco | C: 175 GB liberi; F: 708 GB; G: 652 GB; E: 52 GB | `Get-PSDrive` |
| Sistema | Windows 10 Pro 22H2 (build 19045); virtualizzazione attiva nel firmware; WSL **non installato** | `wsl.exe --status` (exit 50) |

## Software installato e versioni

| Componente | Versione | Note |
| --- | --- | --- |
| Python | 3.12.3 | `py -3.12`; venv `.venv` |
| PyTorch GPU | 2.13.0a0+rocm7.13.0a20260421 (HIP 7.13.26154) | wheel AMD TheRock, `v2-staging/gfx103X-dgpu`; nightly non testata ufficialmente su gfx1031 |
| PyTorch CPU | 2.12.0+cpu | Python di sistema, con MKL |
| transformers | 5.27.1 | PyPI; contiene `models/qwen4_moe` (`Qwen4MoeForCausalLM`, `Qwen4MoeTextConfig`) |
| gguf-py | 0.19.0 | dal submodule llama.cpp |
| llama.cpp | b13267, `fe1563f36b91` | submodule `third_party/llama.cpp`; binari Windows CPU e Vulkan con SHA256 verificato; `llama-cli --version` → build 13267 |
| Vulkan (llama.cpp) | `Vulkan0: AMD Radeon RX 6700 (10224 MiB)` | `llama-cli --list-devices` |
| Ollama | 0.40.22 (≥ 0.40.21 richiesto) | esegue già modelli `qwen4` su questo PC |
| flash-linear-attention / Triton | **non installabili** | Triton ROCm solo per Linux; Triton CUDA richiede NVIDIA |

Setup riproducibile: `powershell -ExecutionPolicy Bypass -File scripts\setup_windows_rocm.ps1`.

## Risultati

### Correttezza e budget sul nuovo ambiente

| metrica | valore | Δ vs validazione preliminare | comando |
| --- | --- | --- | --- |
| Test di riferimento | tutti superati (GDN chunk = ricorrente Δ 3,0e-7; QSA = densa Δ 0; loop = srotolato Δ 0; hash PLE 0 differenze) | uguale | `py -3.12 reference/test_ref.py` |
| Parametri di inferenza | 149,992M (MTP 13,211M) | uguale | `py -3.12 reference/param_budget.py` |
| Loss iniziale (R = 3) | 10,25–10,41 (ln 32768 = 10,40) | uguale | `scripts/bench_env.py` |

### Throughput del modello di riferimento, un passo di training completo

Passo = forward con MTP, backward e AdamW; batch 1; R = 3; minimo su 3 passi dopo 1 di warm-up (2 su CPU).
Il riferimento usa kernel lenti, in PyTorch puro: questi numeri sono un **limite inferiore**, non la velocità
attesa del codice di training.

| Dispositivo | Precisione | Token | s/passo | token/s | Memoria di picco | Comando |
| --- | --- | --- | --- | --- | --- | --- |
| RX 6700 | fp32 | 256 | 1,313 | **195,0** | 4,26 GiB | `.venv\Scripts\python scripts/bench_env.py --device cuda --dtype fp32 --seq 256 --steps 3 --seed 0` |
| RX 6700 | fp16 autocast | 256 | 1,315 | 194,6 | 3,30 GiB | idem con `--dtype fp16` |
| RX 6700 | bf16 autocast | 256 | 1,468 | 174,4 | 4,52 GiB | idem con `--dtype bf16` |
| RX 6700 | fp32 | 512 | 1,445 | **354,3** | 6,41 GiB | idem con `--dtype fp32 --seq 512` |
| RX 6700 | fp16 autocast | 512 | 1,523 | 336,2 | 5,31 GiB | idem con `--dtype fp16 --seq 512` |
| Ryzen 5 3600, 6 thread | fp32 | 256 | 8,201 | 31,2 | — | `py -3.12 scripts/bench_env.py --device cpu --dtype fp32 --seq 256 --steps 2 --threads 6 --seed 0` |
| Validazione preliminare (2 core) | fp32 | 256 | 6,44 | 39,7 | 5,7 GB RSS | `reference/bench_speed.py`, altro hardware |

### Prestazioni di picco della GPU (GEMM 4096³, misurate)

| Precisione | TFLOP/s |
| --- | --- |
| fp32 | 9,7 |
| fp16 | 18,3 |
| bf16 | 5,2 |

MFU stimata del riferimento (stima, non misura: 6 × 180,3M parametri attivi di calcolo per token,
attenzione esclusa, rapportata al GEMM misurato): 2–4%.

## Anomalie

- **Il riferimento è limitato dalla latenza, non dal calcolo.** Da 256 a 512 token il tempo per passo
  cresce solo del 10% (1,31 → 1,45 s). Pesano i loop Python (sostituzione in avanti del delta rule a chunk,
  ciclo sugli esperti) e il costo di lancio dei kernel HIP su Windows.
- **Oltre i 512 token il riferimento non entra in 10 GB.** A 1024 token fp32 il picco è 11,04 GiB: il driver
  sposta memoria nella RAM condivisa e il passo sale a 7,6 s (135 token/s). A 2048 token va in OOM.
  Le maschere dense T × T della QSA e gli intermedi del chunk non sono adatti al training. Queste due misure
  vengono da un run esplorativo prima del commit, con lo stesso script.
- **bf16 non è nativo su RDNA2**: GEMM a 5,2 TFLOP/s contro 18,3 in fp16. Il training userà fp16 con loss
  scaling, non bf16 come dice la specifica.
- **Il torch ROCm per Windows è lentissimo su CPU**: è compilato con un BLAS generico, senza MKL. Un passo CPU
  da circa 8 s ha superato i 10 minuti e l'ho interrotto. Per i lavori su CPU si usa il torch CPU di sistema.
- **Avvisi innocui** all'avvio del torch ROCm: `CK grouped conv library not found for device gfx1031`
  (MIOpen) e `xnack 'Off' was requested`. Nessun effetto sui risultati.
- **llama.cpp fissato prima del commit della specifica**: b13267 (`fe1563f3`) viene 16 commit prima di
  `45ada8cc`, il commit citato in `PROMPT.md`. In `qwen4exp.cpp` cambiano la testa LM opzionale e il percorso
  senza KV cache dell'indexer; la generazione con cache resta uguale. Da ricontrollare al Gate G1.
- **Requisiti del convertitore in conflitto**: llama.cpp fissa `transformers==4.57.6`, senza `qwen4_moe`, e
  `torch==2.11` CPU. Ho installato solo `gguf-py`; la conversione va provata in G1.

## Decisioni e prossimi passi

- Tutto il lavoro gira su questo PC, Windows nativo: training su RX 6700 con PyTorch ROCm, export e parità
  con i binari llama.cpp CPU e Vulkan, Ollama per Windows. Niente WSL: ROCm in WSL non supporta RDNA2.
- Senza Triton, la Fase 1 ha bisogno di kernel PyTorch efficienti: delta rule a chunk vettorizzato (WY,
  `solve_triangular`), MoE con ordinamento dei token e GEMM per esperto, QSA con SDPA e selezione a blocchi.
  FLA resta un backend opzionale per Linux.
- **Stima, da verificare in Fase 1**: con kernel efficienti, il 15–25% del GEMM fp16 misurato dà circa
  2,5–4k token/s, quindi 0,2–0,35B token al giorno. Il budget di token si fissa con l'utente dopo la misura
  della Fase 1.
- La matrice di ablation della Fase 3 andrà ridotta per stare su una sola GPU consumer.
- Prossimo passo: Fase 1, modello in `alba/`, test di equivalenza e Gate G1 (catena GGUF → llama.cpp → Ollama
  su pesi casuali).
