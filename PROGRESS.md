# Stato di Alba

Ultimo aggiornamento: 16 dicembre 2026. **Progetto in pausa per decisione dell'utente** dopo il Gate G3
(`reports/03_ablation.md`): restano aperte le decisioni su loop e MTP (vedi «Progetto in pausa» in fondo).

## Fatto

- Specifica e piano di lavoro: `PROMPT.md`.
- Config verificata: `configs/alba-150m.yaml`, 149,99M parametri di inferenza (MTP da 13,21M a parte).
- Implementazione di riferimento e test: `reference/`, tutti i test superati su CPU (anche su questo PC).
- Validazione preliminare: `reports/validazione_preliminare.md`.
- **Fase 0**: audit dell'ambiente, risposte dell'utente, `LICENSE` (Apache-2.0), `pyproject.toml`,
  llama.cpp come submodule, `scripts/setup_windows_rocm.ps1`, `scripts/bench_env.py`, Gate G0.
- **Fase 1**: `alba/` (config, modello con loop e cache, export HF srotolato, checkpoint), `tests/` (25 test),
  tokenizer temporaneo, `scripts/convert_gguf.py`, `scripts/parity.py`, `scripts/bench_train.py`;
  catena checkpoint casuale → HF ufficiale → GGUF F32/F16/Q8_0/Q4_K_M → llama.cpp → `ollama run` funzionante.

## Decisioni dell'utente (Fase 0, 14 dicembre 2026)

- Lingue: **italiano + inglese, più codice** come lingua di prima classe (quota di codice più alta del
  default, indicativamente 15–20% del mix: da fissare in Fase 2).
- Hardware: **GPU locale**, AMD Radeon RX 6700 (10 GB) su Windows. Niente cloud.
- Budget di tempo e token: **da decidere dopo la Fase 1**, sul throughput misurato del codice ottimizzato.
- Licenza: **Apache-2.0** per codice e pesi.
- Pubblicazione: **si decide alla fine** (Fase 8). Niente push né upload senza permesso esplicito.

## Decisioni dell'utente (fine Fase 1, 14 dicembre 2026)

- Gate G1: **fermarsi e valutare**; l'utente legge `reports/01_modello_export.md` prima di decidere come chiuderlo.
  Nessun lavoro oltre G1 finché non decide.
- **Gate G1 chiuso (decisione dell'utente, 14 dicembre 2026)**: export accettato come corretto (esatto dove la
  top-k della QSA non ha pareggi); soglie su top-1, Q8_0 e Q4_K_M e frequenza dei pareggi da riverificare in G4
  sul modello addestrato. Prossimo lavoro: collegare i kernel FLA della GDN, poi misurare e fissare il budget.
- Budget di token: **prima ottimizzare** il training (kernel GDN), misurare il nuovo throughput, poi fissare il budget.
  Da fare quando l'utente sblocca G1.
- **Training su GPU in affitto** (vast.ai, RTX 4090 a 0,366 $/h), al posto della RX 6700: cambia la decisione
  «niente cloud» della Fase 0. **Inferenza sempre in locale**: il modello finito si scarica, si esporta in GGUF
  sul PC e gira in Ollama sulla RX 6700 (già verificato in G1: 180 token/s, 100% GPU).
  Setup della macchina: `scripts/setup_linux_cuda.sh`; il codice arriva con un `git bundle` via `scp`
  (nessun remote, nessun push).

## Decisione dell'utente: Alba esperta di codice (14 dicembre 2026)

Cambia la specifica di `PROMPT.md` (lingue e dati, sezioni 2 e 6) e la decisione «IT + EN, più codice» della Fase 0.

- **Uso principale: assistente di programmazione in chat** (richiesta → codice e spiegazione), in Ollama.
- **Molti linguaggi** (Python, JS/TS, Java, C/C++, Go, Rust, SQL, shell, …), non solo Python.
- **Dati quasi solo codice** (indicativamente ≥ 90%); il resto testo tecnico in inglese e italiano.
- Conseguenze che decido io (motivazione: seguono dalla scelta dell'utente):
  - Fase 2: mix di pretraining di codice con licenze permissive e deduplicato, filtrato per qualità; tokenizer
    BPE addestrato su questo mix (stessa regex Qwen3.5, stesso vocabolario 32768 salvo evidenze contrarie).
  - Fase 6: instruction tuning su conversazioni di programmazione, con una quota di richieste in italiano.
  - Valutazione: HumanEval, MBPP e MultiPL-E (più linguaggi) diventano i benchmark principali; HellaSwag & co.
    restano solo come controllo, la perplexity per lingua diventa perplexity per linguaggio.
- Rischi segnalati all'utente: con ≥ 90% di codice le richieste in italiano saranno capite peggio di quelle in
  inglese (la Fase 6 lo attenua solo in parte); molti linguaggi a 150M parametri danno meno profondità in ciascuno.
- L'addestramento lo esegue Claude sulla GPU in affitto (via SSH); noleggio e pagamento restano all'utente.
- **Dati sintetici: niente output di Claude come dati di addestramento tramite abbonamento.** I Consumer Terms
  di Anthropic (in vigore dall'8 ottobre 2025, sezione 3) vietano di usare i servizi «to develop or train any
  artificial intelligence or machine learning algorithms or models» e l'accesso automatizzato senza chiave API.
  Alternativa proposta: generare i dati sintetici sulla GPU in affitto con un modello open-weight la cui licenza
  permetta di addestrare altri modelli (licenza da verificare), con esercizi verificati dai test; più dataset
  aperti con licenze permissive. L'utente ha delegato la scelta («rapporto efficienza/prezzo migliore»).
- **Piano dati (mia decisione, 14 dicembre 2026; quote da rifinire in G2).** Prima i dati aperti già pronti, che
  costano zero; la generazione propria solo per ciò che manca.
  - Codice, ~80–85% del pretraining: `common-pile/stackv2_edu_filtered` (Stack v2 filtrata per valore didattico e
    ridotta ai repository con licenza aperta della lista Blue Oak; contenuto incluso, senza S3 né accordi; 255 GB
    UTF-8, 69,6M documenti; linguaggi non elencati sulla scheda: da verificare su un campione). Riserva:
    `bigcode/the-stack-dedup` (solo licenze permissive, ma con gate HF e termini da accettare dall'utente).
    Scartata `HuggingFaceTB/stack-edu`: solo identificativi, il contenuto va scaricato da Software Heritage con
    un accordo SWH/INRIA e credenziali AWS.
  - Esercizi verificati, ~5–10%: `nvidia/OpenCodeInstruct` (CC BY 4.0, «may be freely used to train models»; 5M
    esempi Python con unit test e percentuale superata, generati con Qwen2.5-32B-Instruct e Qwen2.5-Coder-32B-
    Instruct, entrambi Apache-2.0). Si tengono solo gli esempi con tutti i test superati; attribuzione nel README.
  - Testo tecnico EN/IT, ~5–10%: FineWeb-Edu (EN) e FineWeb-2 `ita_Latn` filtrato per argomenti tecnici
    (licenze da confermare in G2). Niente quota di matematica dedicata: non serve all'obiettivo coding.
  - Fase 6: OpenCodeInstruct (Python) più conversazioni generate sulla GPU in affitto con
    `Qwen/Qwen3-Coder-30B-A3B-Instruct` (Apache-2.0, MoE con ~3B attivi: veloce su una 4090 se quantizzato) per
    gli altri linguaggi e per le richieste in italiano; codice verificato eseguendo i test in un ambiente isolato.
  - Decontaminazione n-gram contro HumanEval, MBPP e MultiPL-E su tutto, dati altrui compresi.
  - Stime, non misure: generazione sintetica 10–20 h di 4090 (4–7 $); pretraining 3–5B token secondo la
    specifica, durata da ricalcolare col throughput FLA.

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

## Decisioni prese in Fase 1 (mie, con motivazione)

- **Nomi dei parametri = nomi runtime di transformers** (`Qwen4MoeForCausalLM`): l'export è una copia indicizzata
  (strato logico `r·8 + i` ← fisico `i`) caricata con `strict=True` nel modello ufficiale, poi `save_pretrained`.
- **Kernel senza Triton**: delta rule a chunk in fp32 con `solve_triangular`; MoE con `torch._grouped_mm`
  (esatto in fp32, verificato su gfx1031); attenzione con SDPA (solo backend MATH su questa GPU).
- **Pretraining con QSA densa** (`attn_mode="dense"`): l'indexer si addestra in Fase 5 con la KL; il modello
  esportato usa comunque la semantica sparsa, verificata contro transformers e llama.cpp.
- **Struttura**: loop, MTP e KL dell'indexer stanno in `alba/modeling.py` invece che in tre file separati
  come in `PROMPT.md` sezione 8 (poche righe ciascuno, condividono lo stato del forward).
- **Tokenizer G1 temporaneo** (`outputs/tokenizer-g1`, fuori da git): stesse scelte del definitivo
  (BPE byte-level, regex Qwen3.5, `<|endoftext|>` = 0 = EOS e reset del PLE); il definitivo arriva in Fase 2.
- **Parità F32 con `-fa off` e cache KV F32**: la flash attention CPU di llama.cpp arrotonda Q a F16.
- **Prompt inglese della parità**: `docs/build.md` di llama.cpp (commit fissato), perché `LICENSE` ha meno di 3000 token.
- **llama.cpp resta a b13267**: la differenza con `45ada8cc` non è servita.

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

# Fase 1 / G1
.venv\Scripts\python -m pytest tests                       # ALBA_TEST_DEVICE=cuda per la GPU
.venv\Scripts\python tokenizer/train_tokenizer.py --out outputs/tokenizer-g1 --vocab-size 32768 --input ".venv/Lib/site-packages/transformers/**/*.py" "third_party/llama.cpp/**/*.md" "third_party/llama.cpp/src/**/*.cpp" "*.md" "reports/*.md"
py -3.12 scripts/make_random_checkpoint.py --eos-token-id 0 --seed 0 --out checkpoints/random-g1.pt
.venv\Scripts\python -m alba.export_hf --checkpoint checkpoints/random-g1.pt --tokenizer outputs/tokenizer-g1 --out outputs/hf/random-g1
.venv\Scripts\python scripts/convert_gguf.py outputs/hf/random-g1 --outfile outputs/gguf/random-g1-f32.gguf --outtype f32 --no-mtp
third_party\bin\b13267\cpu\llama-quantize.exe outputs/gguf/random-g1-f32.gguf outputs/gguf/random-g1-q8_0.gguf Q8_0
.venv\Scripts\python scripts/parity.py --checkpoint checkpoints/random-g1.pt --hf outputs/hf/random-g1 --gguf F32=outputs/gguf/random-g1-f32.gguf F16=... Q8_0=... Q4_K_M=... --out reports/g1/parity_random_sparse.json
.venv\Scripts\python scripts/bench_train.py --seq 2048 --batch 2 --dtype fp16 --checkpointing
# modelli di test della QSA sparsa (mini8 = come mini ma indexer_n_heads=8):
py -3.12 scripts/make_random_checkpoint.py --eos-token-id 0 --seed 0 --out checkpoints/mini-g1.pt --set hidden_size=64 num_attention_heads=2 num_key_value_heads=1 head_dim=32 partial_rotary_factor=0.5 mrope_section=[3,3,2] indexer_n_heads=2 indexer_head_dim=32 indexer_budget=64 linear_num_key_heads=2 linear_num_value_heads=4 linear_key_head_dim=16 linear_value_head_dim=16 num_experts=4 num_experts_per_tok=2 moe_intermediate_size=32 shared_expert_intermediate_size=32 hc_lowrank=8 ngram_vocab_size_base=97 heads_per_ngram=2 split_ngram_parts=1
```

## Punti aperti

- Il beneficio del loop non è dimostrato a scala minima: va deciso con le ablation della Fase 3.
- Il confronto fra rapporti 3:1, 7:1 e solo GDN su MQAR non è conclusivo: da rifare su GPU in Fase 3.
- **G1 alla lettera non superato** (decisione dell'utente richiesta): pareggi esatti nella top-k della QSA
  (somme di ReLU a 0), quasi-pareggi del routing MoE e logit piatti dei pesi casuali. L'export è esatto dove non
  ci sono pareggi. Da misurare in G4 sul modello addestrato: frequenza dei pareggi sul confine della top-k e
  accordo top-1 delle quantizzazioni.
- **RTX 4090 (vast.ai) misurata**: 4921 token/s in bf16 (8 × 2048, checkpointing) col codice PyTorch puro,
  MFU 3,3%; 25 test verdi. Il disco dell'istanza di prova è di 16 GB: per i dati e il training serve
  un'istanza nuova con almeno 100 GB.
- **Throughput di training 1109 token/s** (fp16, 2 × 2048), sotto la stima di 2,5–4k della Fase 0: il tempo va in
  migliaia di piccole operazioni del ciclo a chunk della GDN. Margine di ottimizzazione (chunk più grandi, meno
  operazioni per chunk, CUDA graphs dove possibile) da sfruttare prima del pretraining.
- **hidden 640 non è multiplo di 256**: il Q4_K_M ricade su q5_0/q8_0 per 251 tensori su 533. Da rivalutare in G4.
- Con una sola RX 6700 la matrice di ablation della Fase 3 (R, rapporti, PLE, MoE, MTP, init, 3 seed,
  1–2B token) non è praticabile così com'è: andrà ridotta (meno token per run, 1 seed sulle scelte minori).
  Lo decido in Fase 3 sul throughput misurato.
- Opzione per accelerare: Linux nativo (dual boot) con ROCm e `HSA_OVERRIDE_GFX_VERSION=10.3.0` darebbe
  Triton, quindi FLA e `torch.compile`. Da proporre all'utente solo se il throughput della Fase 1 è troppo basso.
- La wheel ROCm è una nightly di staging (aprile 2026): non testata ufficialmente su gfx1031. Ha superato il
  probe e i passi di training del riferimento, ma va sorvegliata nei run lunghi.

## Fase 2: pipeline dei dati scritta (14 dicembre 2026)

`alba_data/` con `configs/data.yaml`; `python -m alba_data all` esegue: indice di decontaminazione, pulizia,
deduplicazione, tokenizer, shard, report G2. Legge dal Hub in streaming e si ferma alla quota di ogni file.
- Prova locale a 3M token (seed 0, `--root` nello scratchpad, `--workers 8`): 17 gruppi puliti in 25 s,
  tokenizer e shard scritti, report generato. Misure della prova, non del run vero.
- Decontaminazione: indice di 13-gram da HumanEval, MBPP e MultiPL-E (1138 problemi). La prima versione segnava
  il 7% degli esercizi OpenCodeInstruct per sequenze di numeri e cicli comuni (diagnosi su 3000 esempi); escludendo
  le finestre con meno di 5 parole informative si scende allo 0,1%, e i casi rimasti sono veri quasi-duplicati
  (conversione in numeri romani = MBPP 958).
- Filtro italiano tecnico: termini «forti» e ambigui separati; passa lo 0,79–0,95% dei testi (misurato su 15k e 20k
  documenti). Per 160M token servono circa 11 file da 4,8 GB di FineWeb-2: va fatto sulla macchina in affitto.
- `tests/test_data_pipeline.py`: 7 test offline (filtri, decontaminazione, MinHash, shard, stadi completi).

## RTX 4090 con kernel FLA e budget (14 dicembre 2026, istanza vast.ai 64 core, 103 GB)

- Test su CUDA: 38/38 dopo `0137dbc` (i test di equivalenza esatta girano sui kernel PyTorch; quelli FLA, con
  tolleranze relative, confrontano FLA e PyTorch su output, stato, gradienti, documenti impacchettati e decode).
- Throughput (bf16, MTP, checkpointing, seed 0, `reports/throughput/`): PyTorch 4911 token/s; FLA 9523;
  FLA + `torch.compile` 17.664 (8 × 2048) e 17.405 (4 × 4096); con batch più grandi 19.463 (8 × 4096) e 19.647
  (16 × 2048), 16,1 GiB, MFU stimata 13%. Curve di loss uguali a PyTorch. Senza checkpointing: memoria esaurita.
- **Budget scelto dall'utente: 5B token** (`configs/data.yaml`). Stima: ~3 giorni sulla 4090, ~27 $ a 0,37 $/h.
- Pipeline dati sull'istanza: due problemi trovati e corretti (thread OpenBLAS esauriti con 60 processi; italiano
  letto da un solo processo per file). La rete verso il Hub è il limite: ~11 MB/s.

## Pipeline dati a 5B: incidenti (14 dicembre 2026, sera)

- Il primo top-up a 5B cercava solo file non ancora usati: i gruppi con 1–2 shard della Stack (C, Rust, Shell,
  Ruby, Swift), letti fino alla quota 4B, risultavano «esauriti». Corretto in `beafa05`: i task riprendono un file
  saltando i record già letti, e `stats.json` resta come `stats.prev.json` finché il gruppo non è completo.
- Interrompendo quel run, 12 gruppi avevano perso `stats.json`. Gli 11 non italiani vengono ripuliti da zero alla
  quota 5B (la prima pulizia di quei gruppi era durata 15 minuti); per l'italiano ho ricostruito le statistiche dai
  690 file finiti (116.945 documenti, 900,0M caratteri, identici al log), ma i contatori dei filtri di quel
  passaggio sono persi: nel report G2 l'italiano avrà i motivi di scarto solo per il completamento.
- Un `ReadTimeout` del Hub non era un `OSError` e ha fermato la pulizia: ora ogni errore di un task viene
  ritentato fino a 5 volte con pause crescenti (`cc26d38`).
- Il watcher su tmux non ha riavviato la pipeline (tmux non crea sessioni da dentro un'altra sessione): la
  rilancio a mano.

## Fase 4: trainer scritto (14 dicembre 2026)

`python -m alba.train --config configs/train.yaml` (`alba/train.py`, `alba/muon.py`, commit `88c257c`, `6e64f6d`).
- Muon alla Moonlight (Nesterov, 5 passi di Newton-Schulz in bf16, update scalato 0,2·√max(righe, colonne), stesso lr
  e weight decay di AdamW) sulle matrici di attention, GDN, esperti, shared expert, PLE e MTP: 112,3M parametri. I
  blocchi fusi sono ortogonalizzati separatamente (qkv, query|gate per testa, gate|up, q|k dell'indexer), gli
  esperti in batch. AdamW sul resto; niente weight decay su embedding (legata alla testa), tabella n-gram e 1D.
- Dati: finestre da 4096 token non sovrapposte degli shard, visitate una volta in una permutazione con seed; il
  batch di un passo dipende solo da (seed, passo), quindi il resume richiede solo il contatore. `seq_idx` separa i
  documenti e il token dopo un EOS non è un target. WSD: warmup 1%, decadimento lineare sull'ultimo 20%.
- 0,5M token per passo (8 × 4096 × 16 accumuli), bf16, clip 1,0, attention densa (la sparsità è della Fase 5),
  checkpoint a rotazione ogni 1% e milestone ogni 10% (1,5 GB l'uno), salvataggio su SIGTERM.
- Misure: `tests/test_train.py` 5/5 su CPU (resume a metà run bit per bit identico al run continuo). Prova sulla
  4090 col modello vero (seed 0, 1,8M token di prova, `--max-steps 14`): loss LM 10,37 → 7,71, val 7,59, 17,7k
  token/s, 16,5 GiB, carico degli esperti tra 0,35 e 1,9 della media. Dynamo superava il limite di 8 ricompilazioni
  e tornava in eager: limite alzato a 64.

## Fase 3 ridotta: decisione mia (14 dicembre 2026)

Proxy a hidden 256 (`configs/ablations.yaml`): 25,6M parametri unici esclusa l'embedding dei token, 34,0M in tutto.
Misura sulla 4090 (commit `6e64f6d`, seed 0, dati di prova): 40,9k token/s a 16 × 4096, 13 GiB; 32 × 4096 esaurisce
la memoria. A 1–2B token per run e 3 seed la matrice della spec richiederebbe settimane di GPU, quindi:
- 200M token per run (6 volte i parametri del proxy); 3 seed solo su R = 3 contro R = 1, la scelta che può fermare
  il pretraining; R = 1 anche a pari calcolo (328M token: rapporto 1,64 stimato con 6 × parametri attivi, più
  basso del 2,4 del modello pieno perché sul proxy pesano testa e MTP); un seed per 7:1, PLE spento, MTP spento.
- Esclusi, con motivo: solo GDN (il nucleo deve contenere gruppi [GDN…, QSA] interi, vincolo dell'export
  periodico); R = 2 e 4, basi PLE 17k/66k, MoE contro denso e init 1/√R (non implementati o secondari: da
  riprendere solo se R = 3 perde). Niente suite rapida: a 34M e 200M token HumanEval è a zero, decide la val loss.
- Stima: circa 10–11 ore di GPU in tutto, dopo la pipeline dei dati.

## Gate G2 superato (15 dicembre 2026)

`reports/02_dati_tokenizer.md`: 4.999,8M token di training e 17,0M di validazione, 90,0% codice, 1838 documenti
rimossi per sovrapposizione ai benchmark, tokenizer `tokenizer/alba-code` (1,55 token/parola in inglese, 1,69 in
italiano). Dati del commit `cc26d38`, shard su `/workspace/Alba/data/tokens` dell'istanza. Il filtro italiano nel
completamento ha tenuto lo 0,27% dei testi, meno dello 0,79–0,95% stimato in Fase 2.

Ablation della Fase 3 avviate subito dopo (00:00 UTC del 15 dicembre, tmux `abl`, `/workspace/logs/ablations.log`).

## Host vast.ai offline e backup (15 dicembre 2026)

Alle 07:58 UTC l'istanza non accettava più ssh (connessione chiusa prima del login); la console di vast.ai la dava
«Running» ma offline, credito a posto. Ultimo contatto riuscito verso le 00:00 UTC: il vecchio controllo scartava
gli errori di connessione; secondo l'email di vast.ai all'utente l'istanza è offline dalle 1:47 (ora
italiana se l'email usa quella, cioè 00:47 UTC, circa 50 minuti dopo l'avvio delle ablation). Dati tokenizzati e ablation esistevano solo
sull'istanza. Scritto `scripts/remote_sync.py`: gira sul PC, ogni 5 minuti copia per differenza i file remoti
(uno stream tar per lotto, solo lettura dall'istanza), toglie i `step_*.pt` potati in remoto, scrive una riga per
tentativo in `sync.log` ed esce se l'istanza è irraggiungibile da 30 minuti, se compare un errore nel log o se lo
stato raggiunge il valore atteso. Destinazione scelta: `F:\Alba-backup` (dati 10 GB, checkpoint del pretraining).
Provato in locale con un finto remoto (copia, nessuna ricopia, potatura, file cresciuti) e contro l'host offline.

L'istanza è tornata alle 09:19 UTC dopo un riavvio dell'host (`uptime -s`). base-s0 si era fermata alle 00:44:51
UTC al passo 450 (ultimo checkpoint `step_000456.pt` alle 00:44:26), quindi l'host è caduto lì e la GPU è rimasta
ferma circa 8,5 ore; dati (9,4 GB di token) e checkpoint intatti. Ablation ripartite alle 09:24:45 UTC nel tmux `abl`
(log in append), ripresa dal passo 456 a 41k token/s. Backup continuo avviato su `F:\Alba-backup`
(al primo avvio Git Bash trasformava `/workspace` in un percorso Windows e il backup non copiava niente pur
segnando ok: corretto in `b41e2ef`).

Seconda caduta dell'host alle 13:18 UTC (ultimo contatto riuscito; timeout di connessione dalle 13:35). Erano
finite base-s0/s1/s2 (val 2,0895 / 2,0818 / 2,0878) e r1-s0 aveva già scritto il milestone finale in remoto;
copiati sul PC tutti i dati e i risultati delle prove base. Il trasferimento interrotto aveva lasciato un milestone
di r1-s0 troncato (61 di 362 MB) con il nome vero: cancellato, e ora ogni file passa da `.part` (`5769556`).

Nuova istanza (decisione dell'utente dopo la seconda caduta): RTX 4090, 16 core, 62 GB RAM, 100 GB di disco,
stesso torch 2.14.1+cu132, triton 3.8.0, fla 0.6.1; 46 test verdi sulla GPU. Dati (10,08 GB, 69 file) e risultati
delle prove finite caricati dal backup sul PC (circa 3,7 MB/s di upload) e verificati con sha256. Codice di
training identico a quello delle prime prove (`git diff cc26d38 -- alba configs scripts/ablations.py` vuoto).
r1-s0 ripresa dal passo 608 alle 16:35 UTC (righe di log oltre il 608 tolte), 80k token/s come prima; backup
continuo sul PC lanciato come processo staccato da Claude Code, che sotto pressione di memoria aveva interrotto
un caricamento.

## Gate G3: ablation finite (15 dicembre 2026)

Fine alle 23:13:47 UTC (`ablations exit 0`); report `reports/03_ablation.md`, tabella `reports/g3/`. Val loss
(media sui 17 gruppi, 200M token, proxy da 34M):
- base R = 3: 2,0864 ± 0,0041 (3 seed); R = 1 a pari token: 2,1133 ± 0,0030 (3 seed);
- R = 1 a pari calcolo (328M token, 1 seed): 1,9868. **R = 3 non batte R = 1 a pari calcolo** (−0,10 per R = 1).
- Senza PLE 2,1038 (PLE si tiene); 7:1 2,0904 (pari alla base, resta 3:1); senza MTP 2,0783 con il 17% di
  throughput in più (1 seed ciascuno).
Dopo la fine l'istanza `80.81.2.193` rifiuta la chiave ssh (23:20 UTC): riepilogo calcolato sul PC dai `.jsonl`
copiati da `F:\Alba-backup` in `runs/ablations/` (fuori da git). Dati tokenizzati e checkpoint finali sono nel
backup.

## Progetto in pausa (16 dicembre 2026)

L'utente ha messo in pausa il progetto dopo aver letto l'esito del G3, senza decidere su loop e MTP.
Raccomandazione già data all'utente: opzione C (R = 1, circa 8B token) e niente MTP nel pretraining.
Da controllare alla ripresa: che l'istanza vast.ai `80.81.2.193` sia spenta (dopo la fine rifiutava la chiave ssh).
Nessun lavoro finché l'utente non riprende.

## Prossimo passo

1. **Decisione dell'utente** (sezione 7 di `PROMPT.md`: le ablation cambiano la spec):
   - loop: A) R = 3 come da spec, circa 3 giorni su 5B token; B) R = 1 su 5B token, circa 1,9 giorni;
     C) R = 1 con circa 8B token in circa 3 giorni (servono circa 3 ore per altri dati). Tempi stimati.
   - MTP: tenerlo o toglierlo nel pretraining.
2. Nuova istanza (con il backup dei dati su `F:\Alba-backup`), backup continuo dei checkpoint con
   `scripts/remote_sync.py`, poi il pretraining con la config scelta: oltre 12 ore, quindi solo dopo il sì dell'utente.
