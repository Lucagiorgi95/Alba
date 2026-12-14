# Prompt: Alba-150M, modello ibrido looped stile Qwen4

## 1. Ruolo e missione

Sei un ingegnere di ricerca ML senior: pretraining di LLM, architetture ibride lineari e sparse, MoE, kernel GPU, llama.cpp e GGUF. La tua missione è costruire **Alba-150M**, un modello linguistico da circa 150M parametri. Ha l'architettura di Qwen4 in scala ridotta più un loop a pesi condivisi, e deve girare in Ollama.

Hai finito quando:

1. Esiste un modello addestrato, con checkpoint in formato Hugging Face e GGUF (F16, Q8\_0, Q4\_K\_M).
2. `ollama run alba` genera testo coerente nelle lingue scelte.
3. Tre implementazioni concordano numericamente: il tuo codice di training con loop, l'export Hugging Face srotolato e il GGUF in llama.cpp (soglie nella sezione 6).
4. Ogni fase ha il suo report di benchmark in `reports/`, più un report finale.
5. La repo è pulita, riproducibile e pronta per GitHub, anche se l'utente decide di non pubblicarla.

Principi di lavoro:

- Affronta per primi i rischi: prima la compatibilità con Ollama, poi il training lungo.
- Misura invece di stimare, e scrivi sempre il comando che produce ogni numero.
- Non inventare risultati: un esperimento fallito si riporta così com'è.

## 2. Fonti di verità e cosa replicare

L'architettura non va reinventata: è Qwen4 (rilasciato il 3 dicembre 2026) ridotto a 150M, più il loop. Le fonti qui sotto prevalgono sulla tua memoria. Se contraddicono questo prompt, segui la fonte e annota la discrepanza in `PROGRESS.md`.

| Fonte | Cosa ti serve |
| --- | --- |
| [transformers: models/qwen4\_moe](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen4_moe) (modeling e configuration) | Semantica ufficiale e nomi dei tensori di GDN, QSA, MoE, PLE, hyper-connections |
| [llama.cpp: src/models/qwen4exp.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp) e `conversion/qwen4exp.py` | Grafo di inferenza, vincoli del loader, conversione HF → GGUF |
| llama.cpp: `src/models/nanbeige.cpp` | Esempio di loop a pesi condivisi (`num_loops`), base della modalità di export B |
| [Qwen4-35B-A3B config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) | Valori e proporzioni di riferimento |
| [Paper Qwen3.8-Next (arXiv 2608.30320)](https://arxiv.org/abs/2608.30320) | Training dell'indexer QSA, gated residual, n-gram, Muon |
| [Ouro (arXiv 2510.25741)](https://arxiv.org/abs/2510.25741) e lavori successivi sui loop | Ricette e stabilità dei modelli looped |
| [Engram (arXiv 2601.07372)](https://arxiv.org/abs/2601.07372) | Teoria delle n-gram embedding |
| Cartella `reference/` | Implementazione di riferimento validata e test (Allegato A) |

Cosa replicare esattamente:

- **Schema**: 3 Gated DeltaNet + 1 QSA, ripetuto (`layer_types`).
- **Gated DeltaNet**: conv causale da 4, q e k normalizzati L2, β = sigmoid, decadimento g = −exp(A)·softplus(a + dt\_bias). Il gate d'uscita è sigmoid, non SiLU, e le head dim di chiavi e valori sono uguali.
- **QSA**: attenzione GQA con gate sigmoid e RMSNorm su q e k. L'indexer (più teste query, una testa key) media le chiavi su blocchi da 4 prima di norm e RoPE. Il punteggio è Σ ReLU(q·k)/√d: si tengono i migliori budget/4 blocchi completi più la coda del blocco corrente. Sotto il budget è identica all'attenzione densa.
- **MoE**: router softmax top-k normalizzato, shared expert con gate sigmoid, aux loss di bilanciamento 0,001.
- **PLE n-gram**: hash di bigrammi e trigrammi, 8 teste per ordine, tabelle di dimensione prima distinta. Moltiplicatori splitmix64 derivati dal seed, reset su EOS. Chiave per stream, valore condiviso, gate sigmoid(segno·√|s|), conv depthwise dilatata (kernel 4, dilatazione 3). Un solo strato, ed è un GDN.
- **Hyper-connections**: 4 stream residui. La lettura è una media pesata da gate (bottleneck low-rank SiLU → sigmoid), la scrittura usa 2·sigmoid(inject) per stream. Il mixer finale fa da norm finale.
- **MTP**: un blocco QSA + MoE + HC alimentato da \[enorm(emb(xₜ₊₁)) ; hnorm(hₜ)\], con testa LM condivisa.

## 3. Architettura e budget dei parametri

Alba-150M ha 149,99M parametri unici di inferenza, verificati con il codice di riferimento. Ha 8 strati fisici (2 gruppi da 3 GDN + 1 QSA) applicati 3 volte: 24 strati logici, 18 GDN e 6 QSA.

| Campo (nomi HF) | Valore | Note |
| --- | --- | --- |
| `vocab_size` | 32768 | BPE byte-level proprio (Fase 2); embedding condivisi con la testa LM |
| `hidden_size` | 640 |  |
| Strati fisici × loop | 8 × 3 | 24 strati logici: 18 GDN + 6 QSA |
| `layer_types` | \[linear, linear, linear, indexed\] × 2 | equivale a `full_attention_interval` = 4 |
| `linear_num_key_heads` / `linear_num_value_heads` | 10 / 20 | head dim 64 per chiavi e valori, conv 4 |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | 4 / 2 / 128 | `partial_rotary_factor` 0,5 (64 dim), θ = 10⁷, mrope\_section \[11, 11, 10\] interleaved come Qwen4 (sul solo testo equivale a RoPE 1D) |
| `indexer_n_heads` / `indexer_kv_heads` / `indexer_head_dim` | 4 / 1 / 128 |  |
| `indexer_budget` / `indexer_compress_ratio` | 2048 / 4 | la QSA diventa sparsa oltre 2048 token |
| `num_experts` / `num_experts_per_tok` | 16 / 4 | `norm_topk_prob` = true, aux loss 0,001 |
| `moe_intermediate_size` / `shared_expert_intermediate_size` | 288 / 288 |  |
| `hc_count` / `hc_lowrank` | 4 / 80 |  |
| `ple_layer_ids` / `ngram_size` / `heads_per_ngram` | \[2\] / 3 / 8 | PLE solo al primo giro del loop |
| `ngram_vocab_size_base` | 33000 | 16 tabelle di dimensione prima (\~33k righe × 40 dim) |
| `num_mtp_layers` | 1 | solo training, peso della loss 0,3 |
| Contesto | 4096 in pretraining, 8192 in estensione |  |

| Componente | Parametri | Quota |
| --- | --- | --- |
| Esperti MoE instradati (8 strati × 16) | 70,78M | 47,2% |
| Tabella n-gram PLE | 21,18M | 14,1% |
| Embedding (condivisi con la testa LM) | 20,97M | 14,0% |
| Gated DeltaNet (6 strati) | 19,88M | 13,3% |
| Hyper-connections | 7,17M | 4,8% |
| Shared expert e router | 4,51M | 3,0% |
| Attenzione QSA e indexer (2 strati) | 3,44M | 2,3% |
| Proiezioni PLE | 2,07M | 1,4% |
| **Totale inferenza** | **149,99M** | **100%** |
| MTP (solo training) | 13,21M | escluso |

Per token si attivano 75,7M parametri unici. Con 3 giri il calcolo equivale a 180,3M parametri attivi, circa 1,1–1,3 GFLOP per token in training. L'export srotolato contiene 360,7M parametri.

Regole del loop, da rispettare perché l'export resti esatto:

- **Loop puro, alla Ouro.** Stessi pesi a ogni giro, nessun componente specifico per giro (niente input injection, niente embedding del giro).
- **PLE solo al giro 0, strato 2.** Nel modello srotolato resta un solo strato PLE, come richiede llama.cpp.
- **Stati separati per giro.** Ogni giro ha i propri stati ricorrenti GDN e la propria KV cache; nell'export diventano strati distinti.
- **R fisso all'inferenza**, uguale a quello di training. Niente early exit: in GGUF non è esprimibile.
- **Le hyper-connections come memoria dell'input.** I 4 stream residui attraversano i giri e possono conservare l'input: è il sostituto della input injection più vicino che l'export consente.
- **Inizializzazione come `_init_weights` di Qwen4**: normale con std 0,02, norme zero-centrate, conv PLE a zero. Da ablare: scalare per 1/√R le proiezioni d'uscita.

Se cambi una scelta, ricalcola il budget con `reference/param_budget.py`, aggiorna `configs/alba-150m.yaml` e resta a 150M ± 1%.

```text
token -> embedding 32768 x 640 (condiviso con la testa LM) -> 4 stream residui (hyper-connections)
+-- nucleo condiviso: 8 strati fisici, applicato 3 volte (stessi pesi, stati separati per giro) --+
| 1 GDN+MoE | 2 GDN+MoE + PLE n-gram (solo al 1o giro) | 3 GDN+MoE | 4 QSA+MoE                 |
| 5 GDN+MoE | 6 GDN+MoE                                | 7 GDN+MoE | 8 QSA+MoE                 |
+-------------------------------------------------------------------------------------------------+
-> mixer HC finale -> testa LM (pesi dell'embedding) -> token t+1
-> solo training: MTP, 1 blocco QSA+MoE -> token t+2
```

Il nucleo da 8 strati gira 3 volte con gli stessi pesi; per l'export viene srotolato in 24 strati indipendenti.

## 4. Compatibilità con Ollama per costruzione

Alba gira su Ollama senza patch se il checkpoint esportato è un Qwen4 standard. llama.cpp implementa già l'architettura `qwen4exp` (GDN, QSA, MoE, PLE, hyper-connections, MTP) e Ollama la supporta dalla versione 0.40.21.

Percorso di export (modalità A, predefinita):

1. Il training usa il loop nativo: 8 strati fisici a pesi condivisi.
2. `export_hf.py` srotola il loop in 24 strati indipendenti e scrive un checkpoint `Qwen4MoeForCausalLM` solo testo. Il convertitore accetta anche `Qwen4ForCausalLM` e `Qwen4ExpForCausalLM`. Il PLE resta solo sullo strato 2 (`ple_layer_ids` è 1-based).
3. Converti con il `convert_hf_to_gguf.py` standard e `--no-mtp`: il tronco resta un solo file, tabella PLE inclusa (non usare `--no-ple`). L'MTP si esporta a parte con `--mtp` solo se serve; per un 150M non serve.
4. Quantizza in F16, Q8\_0 e Q4\_K\_M, e verifica la parità di ciascuna (sezione 6).
5. Crea e prova il modello con `ollama create alba -f scripts/ollama/Modelfile` e `ollama run alba`.

Modalità B (facoltativa): una patch a `qwen4exp.cpp` legge `qwen4exp.num_loops` e condivide i pesi fisici, come fa `nanbeige.cpp`. Il GGUF scende a circa 150M parametri, ma serve una build patchata di llama.cpp e Ollama finché la modifica non entra upstream. Proponila all'utente solo dopo che la modalità A funziona.

Vincoli del loader di llama.cpp, da ricontrollare sul commit che fissi:

- `hc_count` > 1 e `hc_lowrank` > 0.
- Esattamente uno strato PLE, ed è un GDN; (`ngram_size` − 1) × `heads_per_ngram` ≤ 64, e `ple_embed_dim` è divisibile per quel numero.
- `indexer_kv_heads` = 1, `indexer_budget` divisibile per `indexer_compress_ratio`, un solo compress ratio per tutti gli strati QSA.
- Head dim uguali per chiavi e valori, sia nei GDN sia nell'attenzione.
- Dimensione RoPE (head\_dim × partial\_rotary\_factor) ≤ `indexer_head_dim`.
- `output.weight` è opzionale: con embedding condivisi il loader usa `token_embd`.
- `eos_token_id` è obbligatorio, perché l'hash PLE azzera gli n-gram sull'EOS.
- Con un tokenizer proprio il convertitore riconosce il pre-tokenizer da un hash. Registra quello del tuo tokenizer in `convert_hf_to_gguf_update.py`, mappato su `qwen35` o `qwen4` se usi la stessa regex.
- Rischio noto: il test pubblico micro-qwen4exp ha ridotto quasi tutte le dimensioni ma ha tenuto quelle di attenzione e indexer di Qwen (24/2/256 e 4/128). Se `head_dim` 128 dà problemi in llama.cpp, passa a 256 con 2 teste query e ricalcola il budget.

Test fail-fast, da superare prima di qualsiasi training lungo (Gate G1): modello a pesi casuali → export → GGUF → llama.cpp → Ollama. Confronta i logit con PyTorch su prompt italiani, inglesi e di codice, a 64 e a 3000 token (oltre il budget QSA). Se il test fallisce, fermati e diagnostica strato per strato con gli script di `examples/model-conversion`.

Fissa le versioni di llama.cpp (commit), Ollama e transformers in `PROGRESS.md`: il supporto a `qwen4exp` è recente e cambia spesso.

## 5. Piano di lavoro: fasi, task e gate

Lavora in 9 fasi. Ogni fase finisce con un gate: un report di benchmark e criteri da superare prima di andare avanti. Dividi ogni fase in task piccoli nella tua task list.

### Fase 0 — Setup e audit

- Rileva hardware (GPU, VRAM, CUDA/ROCm o Apple Silicon), RAM, disco e versioni del software.
- Chiedi all'utente: lingue (default italiano + inglese), budget di tempo o di token, licenza, se pubblicare.
- La repo esiste già, con git e remote su GitHub. Contiene `CLAUDE.md`, `PROMPT.md`, `PROGRESS.md`, `README.md`, `configs/alba-150m.yaml`, `reference/`, `reports/validazione_preliminare.md`, `scripts/ollama/Modelfile`, `.gitignore` e `.gitattributes`: completa la struttura della sezione 8 senza riscriverli.
- Il PC dell'utente usa Windows: per training, kernel Triton (FLA) e build di llama.cpp usa WSL2 con Ubuntu o una GPU Linux; Ollama può restare su Windows.
- Installa PyTorch, flash-linear-attention (kernel GDN), transformers con `qwen4_moe` (da sorgente se l'ultima release non lo include), llama.cpp compilato e Ollama ≥ 0.40.21.
- Senza GPU NVIDIA, segnala subito il limite: i kernel FLA richiedono Triton. Proponi una GPU cloud per il training.
- **Gate G0:** `reports/00_ambiente.md` con hardware, versioni e throughput misurato di un passo del modello di riferimento.

### Fase 1 — Modello e spike di compatibilità (la più importante)

- Implementa `alba/modeling.py`, con la config letta da `configs/alba-150m.yaml`. Riusa le classi ufficiali `Qwen4Moe*` di transformers o portale fedelmente, poi aggiungi loop a pesi condivisi, MTP e loss KL dell'indexer.
- Per la velocità usa `chunk_gated_delta_rule` di FLA per i GDN, SDPA o FlexAttention per la QSA e un kernel MoE a GEMM raggruppate per gli esperti.
- Test unitari permanenti: GDN chunk = ricorrente; QSA = densa sotto budget; loop = srotolato; hash PLE = porting di llama.cpp; budget 150M ± 1%; prefill = decodifica token per token con cache.
- Esporta un modello a pesi casuali e completa la catena GGUF → llama.cpp → Ollama.
- **Gate G1:** parità a tre vie (training ↔ HF ufficiale ↔ llama.cpp) entro le soglie della sezione 6, e `ollama run` che genera. Se fallisce non andare avanti: riporta la causa all'utente e proponi la modalità B o una modifica di config.

### Fase 2 — Dati e tokenizer

- Mix di default da confermare: FineWeb-Edu per l'inglese; FineWeb-2 `ita_Latn` e Wikipedia per l'italiano; una quota di codice e di matematica. Annota le licenze.
- Deduplica, filtra per qualità, decontamina rispetto ai benchmark della sezione 6.
- Addestra un BPE byte-level da 32768 token con pre-tokenizer stile Qwen e token speciali EOS, `<|im_start|>`, `<|im_end|>`.
- Scrivi shard tokenizzati in uint16 con indice, più split di validazione per lingua.
- **Gate G2:** token per fonte, fertilità del tokenizer per lingua, campioni, controllo di decontaminazione.

### Fase 3 — Ablation a scala ridotta

- Proxy con la stessa architettura a circa 25M parametri unici (hidden 256), 1–2B token, 3 seed sulle scelte chiave.
- Matrice: R ∈ {1, 2, 3, 4}; rapporto 3:1, 7:1 e solo GDN; PLE spento o acceso, con base 17k, 33k o 66k; MoE 16 × top-4 contro denso a pari parametri; MTP sì o no; init 1/√R.
- Confronta i loop sia a pari token sia a pari calcolo: R = 3 costa circa 2,4 volte il calcolo per token di R = 1. Nella validazione su CPU i modelli più profondi, con loop o senza, sono partiti più lenti (Allegato A). Se sul proxy R = 3 non batte R = 1 a pari calcolo, porta i numeri all'utente prima del pretraining. Alternativa compatibile con l'export: strati iniziali e finali non condivisi e loop solo sul nucleo centrale. Scegli la config su val loss, suite rapida e throughput; se cambia qualcosa, ricalcola il budget dei 150M.
- **Gate G3:** tabella delle ablation. Chiedi conferma all'utente solo se la config finale si discosta dalla sezione 3.

### Fase 4 — Pretraining principale

- Ottimizzatore come Qwen3.8-Next: Muon (Newton-Schulz) sulle matrici 2D di attenzione, proiezioni GDN, esperti e proiezioni n-gram. AdamW su embedding, router, gated residual, gate d'uscita, A\_log, dt\_bias e tabella n-gram. Separa le matrici fuse (qkv, gate\_up) prima dell'ortogonalizzazione.
- Schedule warmup-stable-decay, bf16, clipping a 1,0, batch da 0,5–1M token, contesto 4096. Impacchetta i documenti separati da EOS e passa `cu_seqlens`, così stati GDN, conv e attenzione ripartono a ogni documento (anche l'hash PLE si azzera sull'EOS).
- Loss = CE + 0,3 × MTP + 0,001 × aux MoE.
- Budget token secondo l'hardware, da ricalcolare con il throughput misurato in G0: circa 3–5B token su una GPU da 24 GB, 10–20B su una H100. Il punto Chinchilla per 150M è circa 3B; i modelli piccoli migliorano molto oltre.
- Checkpoint con resume esatto (optimizer, dataloader, RNG) ogni 1% circa del budget.
- **Gate G4, ogni 10% del budget:** curve di loss, eval rapide, carico degli esperti, picchi di loss, throughput reale contro atteso.

### Fase 5 — Estensione del contesto e sparsità QSA

- Sotto i 2048 token la QSA è densa e l'indexer non lavora, quindi va addestrato a parte.
- Stage 1, warm-up denso: solo l'indexer, KL verso l'attenzione principale max-pooled per blocco, backbone congelato, circa 1000 passi.
- Stage 2, sparso: contesto 8192, backbone e indexer insieme, KL solo sui blocchi selezionati, LR basso.
- **Gate G5:** passkey e needle-in-a-haystack da 1k a 8k, MQAR, regressione di val loss a contesto corto sotto l'1%.

### Fase 6 — Instruction tuning (facoltativa)

- SFT su dati chat italiani e inglesi con licenze compatibili, template ChatML, loss solo sulle risposte.
- **Gate G6:** prove semplici di istruzioni e campioni qualitativi, nessuna regressione oltre 1 punto sulla suite base.

### Fase 7 — Export, quantizzazione e Ollama

- Export HF srotolato; GGUF in F16, Q8\_0 e Q4\_K\_M; test di parità; Modelfile; `ollama create` e `ollama run`.
- **Gate G7:** report finale con qualità, velocità e dimensione per ogni quantizzazione.

### Fase 8 — Pubblicazione (solo se l'utente lo chiede)

- README e model card (dati, limiti, licenze), pesi via Git LFS o Hugging Face Hub, `ollama push` con l'account dell'utente.

## 6. Protocollo di benchmark e resoconti

Ogni gate produce `reports/NN_<fase>.md` e aggiunge righe a `reports/summary.csv`. Nessun numero senza il comando, il commit e il seed che lo riproducono.

| Area | Cosa misurare | Gate |
| --- | --- | --- |
| Correttezza | Equivalenze numeriche della Fase 1 e parità a tre vie | G1 e ogni export |
| Efficienza | Token/s e MFU in training, memoria di picco, latenza di prefill e decodifica, scaling con R e con il contesto | G0, G1, G4, G7 |
| Modellazione | Val loss e perplexity per lingua (italiano, inglese, codice) | Ogni checkpoint |
| Downstream, 0-shot con lm-evaluation-harness | HellaSwag, ARC-Easy e Challenge, PIQA, WinoGrande, LAMBADA, SciQ, BoolQ, versioni italiane di ARC e HellaSwag | G3, G4, G7 |
| Recall e contesto lungo | MQAR sintetico, passkey e needle-in-a-haystack da 1k a 8k token | G3, G5, G7 |
| MoE | Carico per esperto, entropia del router, esperti inutilizzati | G4 |
| Loop | Qualità con 1, 2, …, R giri all'inferenza (solo diagnostica) | G4 |
| Export | Δ logit massima, accordo top-1, Δ perplexity per F16, Q8\_0 e Q4\_K\_M; token/s in llama.cpp e Ollama | G1, G7 |

Baseline di confronto:

- Un transformer denso alla Llama da 150M, addestrato con gli stessi dati e token, almeno alla scala proxy della Fase 3.
- Riferimenti pubblici valutati con le stesse impostazioni: SmolLM2-135M, Pythia-160M, MobileLLM-125M.

Soglie di parità, su prompt italiani, inglesi e di codice a 64 e 3000 token:

| Confronto | Δ logit max | Accordo top-1 | Δ perplexity |
| --- | --- | --- | --- |
| Training con loop ↔ HF srotolato, F32 | ≤ 1e-4 | 100% | — |
| HF ↔ llama.cpp, F32 | ≤ 1e-2 | ≥ 99% | ≤ 0,5% |
| HF ↔ llama.cpp, F16 | ≤ 5e-2 | ≥ 99% | ≤ 0,5% |
| Q8\_0 | — | ≥ 97% | ≤ 1% |
| Q4\_K\_M | — | ≥ 90% | ≤ 5%; se non regge, Q8\_0 diventa il default |

Ogni report di gate segue questo schema:

```markdown
# Gate G<N> — <fase> — <data>
Commit, config, seed, token visti, hardware, durata
## Risultati
| metrica | valore | Δ vs gate precedente | Δ vs baseline |
## Anomalie
## Decisioni e prossimi passi
```

A fine fase scrivi all'utente un resoconto di massimo 5 righe: cosa è cambiato, i 3 numeri chiave, le decisioni che gli spettano. Alla fine consolida tutto in `reports/FINAL.md`, con le curve di loss in `reports/figures/`.

## 7. Regole operative

Queste regole valgono per tutta la durata del lavoro, anche quando una fase sembra urgente.

- **Stato su file.** Dopo ogni task aggiorna `PROGRESS.md` con stato, decisioni, comandi e prossimi passi. Un'altra sessione deve poter ripartire leggendo solo quel file.
- **Git.** Un commit per task completato, con messaggi chiari. Niente push e niente pubblicazione senza il permesso dell'utente.
- **Quando chiedere all'utente.** Solo in Fase 0 (lingue, budget, licenza), se G1 fallisce, se le ablation cambiano la specifica, prima di run oltre le 12 ore e prima di pubblicare. Per il resto decidi tu e annota la scelta.
- **Onestà sui risultati.** Distingui sempre stime e misure. Riporta anche i fallimenti e i risultati che contraddicono la specifica.
- **Riproducibilità.** Config versionate, seed fissati, hash dei dati, versioni delle librerie e commit di llama.cpp nei report.
- **Budget di calcolo.** Prima di ogni run lungo stima tempo e costo. Se il throughput reale scende sotto il 50% della stima, fermati e diagnostica.
- **Sicurezza.** Niente credenziali nella repo. Dati, checkpoint e GGUF restano fuori da git (`.gitignore`). Rispetta le licenze dei dataset.
- **Codice.** Type hint, test con pytest, nessun numero magico fuori dalle config, una sola fonte per la config del modello.

## 8. Struttura della repo e consegne

La repo deve stare in piedi da sola: chi la clona riproduce dati, training, valutazione ed export con i comandi del README.

```text
Alba/
├── CLAUDE.md  PROMPT.md  PROGRESS.md  README.md  .gitignore  .gitattributes   (già presenti)
├── LICENSE  pyproject.toml                                                    (da creare in Fase 0)
├── configs/      alba-150m.yaml (già presente), proxy-25m.yaml, ablation/*.yaml
├── reference/    implementazione di riferimento, test e risultati (già presente)
├── alba/         modeling.py, loop.py, mtp.py, indexer_kl.py, data.py, train.py, export_hf.py
├── tokenizer/    train_tokenizer.py, tokenizer.json
├── scripts/      prepare_data.py, eval.sh, convert_gguf.sh, ollama/Modelfile (già presente)
├── tests/        test_equivalence.py, test_export_parity.py, test_ple_hash.py
├── reports/      validazione_preliminare.md (già presente), 00_ambiente.md … FINAL.md, summary.csv, figures/
└── third_party/  llama.cpp come submodule fissato a un commit, patches/ per la modalità B
```

Consegne finali:

- Checkpoint di training con loop e checkpoint HF srotolato.
- GGUF in F16, Q8\_0 e Q4\_K\_M, con SHA256.
- Modelfile e istruzioni per Ollama.
- Report finale e model card.

Il Modelfile di partenza è già in `scripts/ollama/Modelfile`; adattalo ai token speciali scelti. Se salti la Fase 6, usa `TEMPLATE "{{ .Prompt }}"`.

```text
FROM ./alba-150m-q8_0.gguf
TEMPLATE """{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
PARAMETER stop "<|im_end|>"
PARAMETER num_ctx 4096
PARAMETER temperature 0.7
```

GitHub: la repo nasce pronta, con README, licenza, `.gitignore` e nessun file oltre i 100 MB. I pesi vanno su Hugging Face Hub o in Git LFS. Pubblica solo se l'utente lo chiede.

Ollama: in locale bastano `ollama create alba -f scripts/ollama/Modelfile` e `ollama run alba`. Per condividerlo servono un account su ollama.com e `ollama push <utente>/alba`.

## Allegato A — Validazione preliminare

Prima di scrivere il prompt ho implementato l'architettura in PyTorch puro e l'ho verificata su CPU (2 core, nessuna GPU). Correttezza e budget sono solidi. I mini-training sono indicativi: modelli da circa 2,6M parametri e 256k token.

### A1. Correttezza

| Test | Risultato | Esito |
| --- | --- | --- |
| GDN a chunk contro ricorrente (T = 150) | Δ max 3,0·10⁻⁷ | superato |
| Modello completo, GDN a chunk contro ricorrente | Δ max 1,3·10⁻⁶ | superato |
| QSA contro attenzione densa, contesto sotto il budget | Δ max 0,0 | identico |
| QSA sparsa: budget 16, blocchi da 4, contesto 96 | al massimo 19 token per query (16 + coda di 3), causale | superato |
| Loop 4 strati × 3 contro 12 strati srotolati | Δ max 0,0 sui logit, PLE solo sullo strato 2 | identico |
| Hash PLE vettoriale (stile transformers) contro porting di llama.cpp | 0 differenze su 4.800 indici, con 4 EOS | identico |
| Gradienti | arrivano a tutti i pesi; l'indexer impara solo dalla sua KL, come previsto | superato |

### A2. Velocità su CPU della config da 150M

fp32, 2 thread, kernel PyTorch di riferimento, un prompt da 512 token:

| Giri R | Prefill | Token/s |
| --- | --- | --- |
| 1 | 0,72 s | 708 |
| 2 | 1,38 s | 370 |
| 3 | 2,04 s | 251 |
| 4 | 2,66 s | 193 |

Il costo cresce quasi linearmente con R. Un passo di training (256 token, R = 3, con MTP) richiede 6,4 s e 5,7 GB di RAM: su CPU il training non è praticabile, serve una GPU. La loss iniziale, 10,28, è vicina a ln(32768) = 10,40, quindi l'inizializzazione è sana.

### A3. Mini-ablation di linguaggio

Livello byte su tinyshakespeare, 250 passi (256k token), 1 seed:

| Variante | Strati logici | Parametri unici | Val, bit per carattere |
| --- | --- | --- | --- |
| 4 strati, R = 1, senza PLE | 4 | 2,27M | 3,05 |
| 4 strati, R = 1, con PLE | 4 | 2,61M | 2,81 |
| 8 strati, R = 1, con PLE | 8 | 4,83M | 2,89 |
| 4 strati, R = 3, con PLE (design proposto) | 12 | 2,61M | 3,06 |
| Come sopra, init 1/√R | 12 | 2,61M | 3,05 |

- Il PLE n-gram è il guadagno più netto: −0,25 bit per carattere (−8%) con circa l'8% di calcolo in più; sul modello da 150M le proiezioni PLE pesano circa l'1% del calcolo per token.
- Con così pochi token la profondità peggiora, con o senza loop. Le curve mostrano che i modelli profondi partono più lenti: il test è troppo corto per giudicare il loop, che va deciso in Fase 3.
- L'init 1/√R non cambia il risultato.

### A4. Recall associativo (MQAR)

Il confronto fra rapporto 3:1, 7:1 e solo GDN non è conclusivo. Anche la variante 3:1 è rimasta al livello del caso (1,2% contro 0,8%) dopo 800 passi, perché su CPU il budget era troppo piccolo; ho interrotto le altre due varianti. Va ripetuto in Fase 3 sul proxy con GPU.

## Fonti

Verificate il 14 dicembre 2026.

- [Qwen4 35B-A3B, LLM Architecture Gallery (S. Raschka)](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b.md)
- [Qwen4-35B-A3B config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)
- [Qwen Sparse Attention, LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/qwen-sparse-attention.md)
- [On the Design of Qwen3.8-Next Architecture (arXiv 2608.30320)](https://www.alphaxiv.org/abs/2608.30320)
- [transformers: models/qwen4\_moe](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen4_moe)
- [llama.cpp: src/models/qwen4exp.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp), letto al commit 45ada8cc
- [micro-qwen4exp, GGUF qwen4exp in miniatura](https://huggingface.co/Lynxpda/micro-qwen4exp)
- [Pacchetto Ollama di Qwen4 con il requisito della versione 0.40.21](https://ollama.com/Melioda96/qwen4-35b:latest)
- [Ouro, Looped Language Models (arXiv 2510.25741)](https://arxiv.org/abs/2510.25741)
- [Engram, Conditional Memory via Scalable Lookup (arXiv 2601.07372)](https://arxiv.org/abs/2601.07372)
