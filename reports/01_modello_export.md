# Gate G1 — Modello di training ed export fino a Ollama — 14 dicembre 2026

Commit: codice `62a53e4` (modello e test), strumenti `97ba224` (tokenizer, conversione, parità, benchmark).
Config: `configs/alba-150m.yaml` (R = 3, 149,992M parametri di inferenza). Seed 0 per tutti i checkpoint.
Token visti: nessuno (pesi casuali). Hardware: Ryzen 5 3600 + Radeon RX 6700 10 GB, Windows 10 (vedi `00_ambiente.md`).
Durata della fase: circa 5 ore. Dati grezzi in `reports/g1/`.

## Esito in breve

- **La catena di export funziona e l'export è esatto**: training con loop → HF ufficiale srotolato → GGUF →
  llama.cpp → Ollama. Dove la QSA non deve scegliere fra blocchi in parità, llama.cpp in F32 riproduce HF entro
  **5,7e-6** sui logit (soglia 1e-2), con top-1 al 100%. Il percorso sparso della QSA in llama.cpp coincide con
  transformers **al bit** (Δ = 0,0) su un modello di test senza parità.
- **Le soglie della sezione 6 non sono soddisfatte alla lettera** su un modello a pesi casuali, per tre motivi che
  non dipendono dall'export (sezione Anomalie): pareggi esatti nella top-k dell'indexer, inversioni del routing MoE
  e logit piatti. Il loop PyTorch e HF ufficiale, entrambi in F32 sulla stessa GPU, si discostano fra loro quanto
  llama.cpp da HF. Serve la decisione dell'utente (sezione 7: «se G1 fallisce»).
- `ollama run` genera: 180 token/s in decodifica (Q8_0, 100% GPU).
- Throughput di training del codice ottimizzato: **1109 token/s** (fp16, 2 × 2048 token), circa 96M token al giorno.

## Risultati

### Equivalenze della Fase 1 (`pytest`, permanenti)

| Test | Esito | Comando |
| --- | --- | --- |
| GDN a chunk = ricorrente (kernel e modello) | Δ < 1e-4 | `pytest tests/test_equivalence.py` |
| QSA = attenzione densa sotto il budget | Δ = 0 | idem |
| Loop = modello srotolato (QSA densa e sparsa) | Δ = 0 | idem |
| Prefill = decodifica token per token con cache (anche QSA sparsa, EOS nel prompt) | Δ < 1e-4 | idem |
| Documenti impacchettati (`seq_idx`) = documenti separati | Δ < 1e-4 | idem |
| Modello = implementazione di riferimento (logit, loss LM, loss MTP) | Δ < 1e-4 | idem |
| Hash PLE = porting di llama.cpp = transformers | identici | `pytest tests/test_ple_hash.py` |
| Loop ↔ `Qwen4MoeForCausalLM` ufficiale (eager e SDPA, sotto e sopra il budget), `generate` con cache, `save_pretrained` → `from_pretrained` | Δ ≤ 1e-4, top-1 100% | `pytest tests/test_export_parity.py` |
| Gradienti: tutto impara dalla loss LM tranne l'indexer, che impara solo dalla KL | ok | `pytest tests/test_equivalence.py` |
| MoE con `torch._grouped_mm` = ciclo sugli esperti | Δ < 1e-4 | idem (solo GPU) |
| Budget 150M ± 1% | 149,992M (MTP 13,211M) | idem |

Esito: 25 test superati su GPU (`ALBA_TEST_DEVICE=cuda .venv\Scripts\python -m pytest tests`), 17 superati e
3 saltati su CPU con il torch di sistema (i 3 richiedono transformers o la GPU).

### Export

| Passo | Risultato | Comando |
| --- | --- | --- |
| Checkpoint casuale | `checkpoints/random-g1.pt`, 149,992M | `py -3.12 scripts/make_random_checkpoint.py --eos-token-id 0 --seed 0 --out checkpoints/random-g1.pt` |
| Tokenizer temporaneo G1 | BPE byte-level 32768, regex Qwen3.5, EOS = 0; addestrato su 62 MB di testo locale (sorgenti transformers e documentazione llama.cpp), 10 s | `.venv\Scripts\python tokenizer/train_tokenizer.py --out outputs/tokenizer-g1 --input ...` (comando completo in `PROGRESS.md`) |
| HF srotolato (24 strati, `Qwen4MoeForCausalLM`) | 1,44 GB F32, 303 tensori, stessi nomi e forme del modello ufficiale | `.venv\Scripts\python -m alba.export_hf --checkpoint checkpoints/random-g1.pt --tokenizer outputs/tokenizer-g1 --out outputs/hf/random-g1` |
| GGUF F32 / F16 | 1444 MB / 724 MB, 533 tensori, `qwen4exp`, pre-tokenizer `qwen35` | `.venv\Scripts\python scripts/convert_gguf.py outputs/hf/random-g1 --outfile ... --outtype f32 --no-mtp` |
| Q8_0 / Q4_K_M | 423 MB / 329 MB | `third_party\bin\b13267\cpu\llama-quantize.exe <f32.gguf> <out> Q8_0` |
| Tokenizzazione llama.cpp = tokenizers HF | identica su tutti i 6 prompt | `scripts/parity.py` |
| Ollama | `ollama create alba-g1 -f outputs/ollama/Modelfile.g1` (Q8_0, template grezzo); genera 64 token | `ollama run alba-g1 "Alba è un modello linguistico" --verbose` |

### Parità a tre vie, modello pieno a pesi casuali

Prompt: italiano (`PROMPT.md`), inglese (`docs/build.md` di llama.cpp al commit fissato: `LICENSE` ha solo 2702
token) e codice (`reference/alba_ref.py`), a 64 e 3000 token. llama.cpp: `llama-results`, CPU, cache KV F32,
flash attention spenta, ubatch 512. PyTorch: RX 6700 in F32. Valori peggiori sui 3 prompt.
Comando: `.venv\Scripts\python scripts/parity.py --checkpoint checkpoints/random-g1.pt --hf outputs/hf/random-g1
--gguf F32=... F16=... Q8_0=... Q4_K_M=... [--indexer-budget 4096] --out reports/g1/parity_random_{dense,sparse}.json`.

| Confronto | Soglia | 64 token | 3000, QSA densa forzata | 3000, QSA sparsa (budget 2048) |
| --- | --- | --- | --- | --- |
| Loop ↔ HF, F32: Δ max / top-1 | 1e-4 / 100% | **3,6e-6 / 100%** | 9,7e-2 / 99,83% | 2,7e-1 / 99,07% |
| HF ↔ llama.cpp F32: Δ max / top-1 / ΔPPL | 1e-2 / 99% / 0,5% | **5,7e-6 / 100% / 0,00%** | 1,8e-1 / 99,80% / 0,00% (EN: **9,0e-6 / 100%**) | 2,9e-1 / 98,83% / 0,02% |
| HF ↔ llama.cpp F16 | 5e-2 / 99% / 0,5% | 1,9e-1 / 89,1% / **0,05%** | 5,4e-1 / 93,7% / **0,07%** | 5,4e-1 / 93,3% / **0,07%** |
| Q8_0: top-1 / ΔPPL | 97% / 1% | 59,4% / 1,2% | 77,8% / **0,17%** | 77,7% / **0,18%** |
| Q4_K_M: top-1 / ΔPPL | 90% / 5% | 40,6% / **1,0%** | 65,6% / **0,16%** | 65,6% / **0,21%** |

Inversioni del routing MoE fra loop e HF (top-4 diversa, su 72.000 decisioni per prompt da 3000 token): 1, 1 e 34
con QSA densa; 701, 607 e 755 con QSA sparsa. A 64 token: 0 su 1536.

### Parità del percorso sparso su modelli di test (stessa architettura, dimensioni ridotte)

`hidden_size=64`, budget QSA 64 (16 blocchi su fino a 750), prompt a 64, 300 e 3000 token, llama.cpp F32.
Checkpoint creati con `scripts/make_random_checkpoint.py --set ...` (override completi in `PROGRESS.md`).

| Modello | Teste indexer | Loop ↔ HF | HF ↔ llama.cpp a 64 / 300 / 3000 token | Pareggi sul confine della top-k |
| --- | --- | --- | --- | --- |
| `mini-g1` | 2 (P[punteggio = 0] = 1/4) | ≤ 2,7e-7 | 0,0 / 3,1e-2 / 3,0e-2 | sì, dalla posizione 67 (prima selezione che scarta un blocco) |
| `mini8-g1` | 8 (P = 1/256) | ≤ 2,7e-7 (IT), 8,6e-3 (EN), 7,4e-3 (codice) | **0,0 / 0,0** / 1,2e-2 | uno solo esatto (IT, posizione 582) |

Su `mini8-g1` a 3000 token llama.cpp diverge **esattamente** alla posizione 582, l'unico pareggio esatto, e su EN e
codice coincide col loop su tutte le 3000 posizioni. Lì è HF a staccarsi (posizioni 2934 e 2970), su
quasi-pareggi con gap relativo < 1e-5.

### Prestazioni

| Metrica | Valore | Comando |
| --- | --- | --- |
| Training, fp16, 2 × 2048 token, checkpointing, MTP | **1109 token/s**, 5,34 GiB di picco | `.venv\Scripts\python scripts/bench_train.py --seq 2048 --batch 2 --dtype fp16 --checkpointing --steps 3 --warmup 1` |
| Training, fp16, 1 × 4096, checkpointing, MTP | 898 token/s, 5,46 GiB, MFU stimata 5,5% | `... --seq 4096 --batch 1 --dtype fp16 --checkpointing` |
| Training, fp16, 1 × 4096, checkpointing, senza MTP | 931 token/s, 4,45 GiB | `... --no-mtp` |
| Training, fp32, 1 × 4096, checkpointing | 799 token/s, 5,71 GiB | `... --dtype fp32` |
| Training, fp16, 1 × 4096, senza checkpointing | **fallisce** (memoria) | `... --seq 4096 --batch 1 --dtype fp16` |
| Ollama, Q8_0, decodifica (seconda corsa, modello caricato) | 180 token/s; prompt 210 token/s su 9 token; 454 MB in VRAM | `ollama run alba-g1 ... --verbose` |
| llama.cpp CPU, F32, prefill 3000 token | 12–17 s (circa 200 token/s) | `scripts/parity.py` |

Rispetto a G0 (riferimento, 354 token/s a 512 token in fp32) il codice ottimizzato è 3,1× più veloce, e a contesto
8× più lungo. Resta sotto la stima di 2,5–4k token/s fatta in Fase 0: il profilo (`torch.profiler`, un passo da
2 × 2048) mostra 16,8 s di GPU spesi in gran parte in migliaia di piccole operazioni (`select`, `reshape`, `mul`)
del ciclo a chunk della GDN e del suo backward. Il MoE raggruppato pesa circa 2 s.

### Aggiunta: RTX 4090 in affitto (vast.ai), stesso giorno, commit `57d480b`

Macchina: RTX 4090 24 GB, driver 590.48, torch 2.14.1+cu130, Triton 3.8.0, flash-linear-attention 0.6.1
(installato ma **non ancora usato** dal modello). Setup: `bash scripts/setup_linux_cuda.sh`. Dati: `reports/g1/bench_train_4090.jsonl`.

| Configurazione (bf16 salvo dove indicato, checkpointing, MTP) | Token/s | Memoria di picco | MFU stimata |
| --- | --- | --- | --- |
| 8 × 2048 | **4921** | 10,45 GiB | 3,3% |
| 2 × 2048 | 4502 | 5,15 GiB | 3,0% |
| 4 × 4096 | 3634 | 10,46 GiB | 2,5% |
| 1 × 4096 | 2747 | 5,15 GiB | 1,9% |
| 1 × 4096, fp32 | 2597 | 5,41 GiB | 1,8% |
| 1 × 4096 o 4 × 2048 senza checkpointing | memoria esaurita (23,3 GB) | | |

Tutti i 25 test passano sulla 4090 (`ALBA_TEST_DEVICE=cuda python3 -m pytest tests`), dopo due correzioni ai test,
non al modello. La prima: le config piccole avevano un indexer a 2 teste, e la top-k di CUDA rompe i pareggi a 0
diversamente dalla CPU; ora ne hanno 8. La seconda: transformers su GPU con FLA usa kernel Triton in TF32, quindi
il riferimento HF gira ora sulla CPU.

Il codice attuale fa 4,4 volte la RX 6700 (4921 contro 1109 token/s) ma resta a un'MFU del 3%. La stima di
15–37k token/s fatta prima del noleggio supponeva kernel ottimizzati (MFU 10–25%): va verificata dopo aver
collegato i kernel FLA della GDN e `torch.compile`.

## Anomalie

1. **Flash attention CPU di llama.cpp.** Con `-fa` attivo, che è il default `auto`, il kernel CPU arrotonda Q a F16.
   Ne nasce un errore di base di 3e-4 su ogni logit e, a valle, inversioni di routing (Δ fino a 2,9e-2 a 64 token).
   Con `-fa off` il Δ scende a 5,7e-6. Le misure F32 usano quindi `-fa off` e cache F32; la corsa con i default
   resta in `reports/g1/parity_random_fa-on_kv-f16.json`.
2. **Pareggi esatti nella top-k della QSA.** Il punteggio di un blocco è una somma di ReLU, quindi vale esattamente
   0 quando tutte le teste danno prodotto negativo: con 4 teste e pesi casuali capita a 1 blocco su 16. Quando il
   confine della top-k cade fra blocchi a 0, la scelta è indefinita. torch usa il suo ordinamento, ggml CPU
   `std::partial_sort` (non stabile), e i backend GPU di llama.cpp un altro ancora. È una proprietà della specifica
   QSA (la stessa dell'indexer di DeepSeek), non dell'export. Un singolo pareggio cambia l'output del token, e la
   GDN porta la differenza a tutte le posizioni successive.
3. **Quasi-pareggi e routing MoE.** Con pesi casuali le decisioni discrete (top-4 del router, top-512 dei blocchi)
   hanno spesso margini sotto 1e-5 in relativo. Basta l'ordine diverso delle somme in F32 fra due implementazioni
   corrette (loop e HF ufficiale) per invertirle.
4. **Logit piatti.** Coi pesi casuali (std 0,02) il |logit| massimo è 1,5–2,1 su 32768 voci. Lo scarto fra primo e
   secondo candidato ha mediana 0,05–0,15 e nel 10% dei token è sotto 0,006–0,017 (misurato sui logit F32 di
   `it_64` e `en_3000`). L'errore medio sui logit è invece 1,6e-2 per F16, 5e-2 per Q8_0 e 1e-1 per Q4_K_M.
   L'accordo top-1 delle quantizzazioni misura quindi il rumore, non la qualità dell'export. Le ΔPPL, che non soffrono di questo problema, sono ≤ 0,07% per F16 e ≤ 0,21% per Q8_0 e Q4_K_M a
   3000 token.
5. **Quantizzazione con hidden 640.** I K-quant richiedono righe multiple di 256, e 640 non lo è. Il Q4_K_M usa
   quindi un tipo di ripiego per 251 tensori su 533 (164 in q5_0, 37 in q8_0); il Q8_0 per 51 (la tabella PLE, 40
   colonne, resta in F16). Il file Q4_K_M è più grande del previsto (329 MB). Da rivalutare in G4 sul modello
   addestrato.
6. Il convertitore avvisa «Unknown RoPE type: default»: è innocuo (`default` = nessuno scaling).
7. Messaggi di transformers sul ripiego da `causal_conv1d` e FLA ai kernel PyTorch: attesi, su Windows non ci sono.

## Decisioni e prossimi passi

Decisioni mie, già prese:

- Nomi dei parametri del modello di training = nomi runtime HF: l'export è una copia indicizzata (strato logico
  `r·8 + i` ← strato fisico `i`), verificata con `load_state_dict(strict=True)` sul modello ufficiale.
- Tokenizer: registrato come `qwen35` da un wrapper (`scripts/convert_gguf.py`), senza toccare il submodule.
  Il wrapper verifica la regex del pre-tokenizer.
- Parità F32 con `-fa off` e cache F32 (anomalia 1). Le soglie sono ora in `export.parity` della config.
- Struttura del pacchetto: niente `alba/loop.py`, `mtp.py` e `indexer_kl.py` separati. Il loop, l'MTP e la KL
  dell'indexer stanno in `alba/modeling.py`, perché sono poche righe ciascuno e condividono lo stato del forward.
- llama.cpp resta a b13267: la differenza con `45ada8cc` non è servita.

Decisione dell'utente (G1 non superato alla lettera). Proposta:

- Considerare G1 superato per la **correttezza dell'export**, come dimostrato sopra (esatto dove non ci sono
  pareggi, anche nel percorso sparso).
- Rinviare le soglie su top-1, Q8_0 e Q4_K_M a G4 sul modello addestrato, aggiungendo lì la misura dei pareggi
  della QSA.
- La modalità B (loop nativo in llama.cpp) non servirebbe, perché il problema non è il loop. Un cambio di config
  (per esempio 8 teste dell'indexer, +0,65M parametri) ridurrebbe i pareggi coi pesi casuali, ma non è detto che
  conti sul modello addestrato.

Poi il budget di token e di tempo, che l'utente ha rinviato a dopo la Fase 1: con 1109 token/s servono circa
10 giorni per 1B di token.

**Esito (14 dicembre 2026, decisione dell'utente):** G1 chiuso. L'export è accettato come corretto; le soglie su
top-1, Q8_0 e Q4_K_M e la frequenza dei pareggi della top-k QSA si riverificano in G4 sul modello addestrato.
