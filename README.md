# Alba

Alba-150M è un modello linguistico sperimentale da circa 150 milioni di parametri. Riprende in scala ridotta
l'architettura di Qwen4: strati Gated DeltaNet e Qwen Sparse Attention in rapporto 3:1, mixture-of-experts,
embedding n-gram, hyper-connections e multi-token prediction. In più usa un loop: 8 strati fisici applicati
3 volte con gli stessi pesi. L'obiettivo è farlo girare in Ollama.

## Stato

Fasi 0 e 1 completate: modello di training, export fino a Ollama verificato su pesi casuali
(`reports/01_modello_export.md`). Il training non è ancora iniziato.
Dettagli in `PROGRESS.md`.

## Come iniziare

1. Prepara l'ambiente (Windows + GPU AMD RDNA2): `powershell -ExecutionPolicy Bypass -File scripts\setup_windows_rocm.ps1`.
2. Apri questa cartella in un terminale e avvia Claude Code.
3. Incolla il contenuto di `PROMPT.md`, oppure scrivi: «Leggi PROMPT.md e inizia dalla Fase 0».

## Struttura

| Percorso | Contenuto |
| --- | --- |
| `PROMPT.md` | Missione, architettura, piano a fasi, protocollo di benchmark |
| `CLAUDE.md` | Regole che Claude Code legge a ogni sessione |
| `PROGRESS.md` | Stato del lavoro e decisioni |
| `configs/alba-150m.yaml` | Config dell'architettura, unica fonte di verità |
| `reference/` | Implementazione di riferimento, test e benchmark |
| `alba/` | Modello di training (loop, kernel PyTorch, cache), export HF srotolato, checkpoint |
| `tests/` | Equivalenze numeriche permanenti (`pytest`), parità con transformers ufficiale |
| `tokenizer/` | Addestramento del tokenizer BPE byte-level (pre-tokenizer Qwen3.5) |
| `alba_data/`, `configs/data.yaml` | Pipeline dei dati della Fase 2 (`python -m alba_data all`): filtri, decontaminazione, deduplicazione, tokenizer, shard |
| `reports/` | Report dei benchmark per fase |
| `scripts/ollama/Modelfile` | Template per Ollama |
| `scripts/bench_env.py`, `scripts/setup_windows_rocm.ps1` | Audit e benchmark dell'ambiente, setup riproducibile |
| `scripts/convert_gguf.py`, `scripts/parity.py` | Conversione GGUF (llama.cpp fissato) e parità a tre vie |
| `scripts/make_random_checkpoint.py`, `scripts/bench_train.py` | Checkpoint casuale per il Gate G1, throughput di training |
| `third_party/llama.cpp` | llama.cpp come submodule, fissato a b13267 |

## Architettura in breve

| Voce | Valore |
| --- | --- |
| Parametri di inferenza | 149,99M (più 13,21M di MTP solo in training) |
| Strati | 8 fisici × 3 giri = 24 logici (18 Gated DeltaNet, 6 Qwen Sparse Attention) |
| Dimensione nascosta | 640 |
| MoE | 16 esperti, 4 attivi più 1 condiviso |
| Embedding n-gram | bigrammi e trigrammi, 16 tabelle, sullo strato 2 |
| Vocabolario | 32768 token, embedding condivisi con la testa |
| Parametri attivi per token | 75,7M |

## Licenza

Apache-2.0 per codice e pesi: vedi `LICENSE`.
