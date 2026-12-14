# Stato di Alba

Ultimo aggiornamento: 14 dicembre 2026, Fase 0 completata (Gate G0: `reports/00_ambiente.md`).

## Fatto

- Specifica e piano di lavoro: `PROMPT.md`.
- Config verificata: `configs/alba-150m.yaml`, 149,99M parametri di inferenza (MTP da 13,21M a parte).
- Implementazione di riferimento e test: `reference/`, tutti i test superati su CPU (anche su questo PC).
- Validazione preliminare: `reports/validazione_preliminare.md`.
- **Fase 0**: audit dell'ambiente, risposte dell'utente, `LICENSE` (Apache-2.0), `pyproject.toml`,
  llama.cpp come submodule, `scripts/setup_windows_rocm.ps1`, `scripts/bench_env.py`, Gate G0.

## Decisioni dell'utente (Fase 0, 14 dicembre 2026)

- Lingue: **italiano + inglese, più codice** come lingua di prima classe (quota di codice più alta del
  default, indicativamente 15–20% del mix: da fissare in Fase 2).
- Hardware: **GPU locale**, AMD Radeon RX 6700 (10 GB) su Windows. Niente cloud.
- Budget di tempo e token: **da decidere dopo la Fase 1**, sul throughput misurato del codice ottimizzato.
- Licenza: **Apache-2.0** per codice e pesi.
- Pubblicazione: **si decide alla fine** (Fase 8). Niente push né upload senza permesso esplicito.

## Decisioni prese in Fase 0 (mie, con motivazione)

- **Training su Windows nativo con PyTorch ROCm (wheel AMD TheRock, famiglia gfx103X)**, non in WSL2:
  ROCm in WSL supporta solo RDNA3/RDNA4, e WSL non è nemmeno installato. Deviazione da `CLAUDE.md`
  ("WSL2 per training e build"), dovuta all'hardware scelto dall'utente.
- **Niente flash-linear-attention né Triton su questa macchina**: le wheel Triton ROCm esistono solo per Linux.
  Il codice della Fase 1 deve avere kernel PyTorch efficienti per GDN (chunk vettorizzato), MoE e QSA,
  con FLA come backend opzionale su Linux + GPU NVIDIA/ROCm. Niente `torch.compile` su GPU (Inductor richiede Triton).
- **fp16 con loss scaling al posto di bf16** per il training su questa GPU: RDNA2 non ha bf16 nativo
  (matmul misurato: fp16 18,4 TFLOP/s, bf16 5,1, fp32 9,7). Stati ricorrenti GDN, softmax e loss in fp32.
  Rischio da sorvegliare: overflow in fp16; ripiego su fp32 se serve.
- **Due torch**: `.venv` (ROCm) per tutto ciò che usa la GPU; il torch CPU di sistema (`py -3.12`, 2.12.0+cpu)
  per i lavori solo CPU, perché il torch ROCm per Windows usa un BLAS CPU generico, senza MKL,
  ed è lentissimo su CPU (un benchmark CPU da ~1 minuto ha superato i 10 minuti).
- **llama.cpp fissato a b13267, commit `fe1563f3`**: ultima release con binari Windows ufficiali (CPU, Vulkan,
  ROCm). Niente build locale per ora; una build servirà solo per la modalità B.
- **Discrepanza con `PROMPT.md`**: la specifica cita `qwen4exp.cpp` al commit `45ada8cc`, che è 16 commit
  *dopo* b13267. Le differenze in `qwen4exp.cpp` riguardano la testa LM opzionale (`has_lm_head`) e un percorso
  dell'indexer senza KV cache (`set_input_no_mem`); non toccano la generazione con cache. Se al Gate G1 serve,
  si passa alla prima release che include `45ada8cc`.
- **Convertitore**: `requirements-convert_hf_to_gguf.txt` di llama.cpp fissa `torch==2.11` CPU e
  `transformers==4.57.6` (senza `qwen4_moe`). Non li installo: uso transformers 5.27.1 e `gguf-py` del
  submodule (`--no-deps`). Da verificare in G1 che la conversione funzioni così.

## Versioni fissate

| Componente | Versione |
| --- | --- |
| Windows | 10 Pro 22H2, build 19045 |
| Driver GPU AMD | 32.0.21045.29003 |
| Python | 3.12.3 |
| PyTorch (GPU, `.venv`) | 2.13.0a0+rocm7.13.0a20260421, HIP 7.13.26154, indice `rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu` |
| PyTorch (CPU, sistema) | 2.12.0+cpu |
| transformers | 5.27.1 (PyPI, include `models/qwen4_moe`) |
| tokenizers / safetensors | 0.23.3 / 0.8.0 |
| gguf-py | 0.19.0, dal submodule |
| llama.cpp | b13267, commit `fe1563f36b91a9c99b99e1a347e43edde8e5f880` (submodule `third_party/llama.cpp`, binari in `third_party/bin/b13267/`) |
| Ollama | 0.40.22 (Windows; esegue già modelli `qwen4`) |

## Comandi

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows_rocm.ps1      # ambiente completo
py -3.12 reference\test_ref.py                                                # test di riferimento (CPU)
.venv\Scripts\python scripts\bench_env.py --device cuda --dtype fp32 --seq 512   # throughput G0
third_party\bin\b13267\vulkan\llama-cli.exe --list-devices
```

## Punti aperti

- Il beneficio del loop non è dimostrato a scala minima: va deciso con le ablation della Fase 3.
- Il confronto fra rapporti 3:1, 7:1 e solo GDN su MQAR non è conclusivo: da rifare su GPU in Fase 3.
- llama.cpp e Ollama non sono ancora stati eseguiti sul modello: è il Gate G1.
- Con una sola RX 6700 la matrice di ablation della Fase 3 (R, rapporti, PLE, MoE, MTP, init, 3 seed,
  1–2B token) non è praticabile così com'è: andrà ridotta (meno token per run, 1 seed sulle scelte minori).
  Lo decido in Fase 3 sul throughput misurato.
- Opzione per accelerare: Linux nativo (dual boot) con ROCm e `HSA_OVERRIDE_GFX_VERSION=10.3.0` darebbe
  Triton, quindi FLA e `torch.compile`. Da proporre all'utente solo se il throughput della Fase 1 è troppo basso.
- La wheel ROCm è una nightly di staging (aprile 2026): non testata ufficialmente su gfx1031. Ha superato il
  probe e i passi di training del riferimento, ma va sorvegliata nei run lunghi.

## Prossimo passo

Fase 1: `alba/modeling.py` con kernel PyTorch efficienti (GDN a chunk vettorizzato, MoE raggruppato,
QSA con SDPA), test di equivalenza permanenti, export HF srotolato e catena GGUF → llama.cpp → Ollama
su un modello a pesi casuali (Gate G1). Poi misura del throughput reale e decisione sul budget con l'utente.
