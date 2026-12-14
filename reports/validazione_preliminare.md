# Validazione preliminare di Alba-150M

Data: 14 dicembre 2026. Ambiente: container Linux con 2 core CPU, 7 GB di RAM e nessuna GPU;
Python 3.13, PyTorch 2.15.0. Implementazione seguita: transformers `models/qwen4_moe` (branch main)
e llama.cpp `src/models/qwen4exp.cpp` (commit 45ada8cc).

In sintesi: l'architettura è coerente, il budget è 149,99M, l'export srotolato è esatto e l'hash PLE
coincide con quello di llama.cpp. I mini-training confermano il PLE, ma sono troppo corti per giudicare il loop.

## 1. Budget dei parametri

Comando: `python reference/param_budget.py`

Config: hidden 640, vocab 32768 (embedding condivisi), 8 strati fisici (2 × [3 GDN + 1 QSA]) × 3 giri,
GDN 10/20 teste da 64, QSA 4/2 teste da 128 con indexer 4 × 128 (budget 2048, blocchi da 4),
MoE 16 esperti top-4 da 288 + 1 condiviso da 288, hyper-connections 4 × rango 80,
PLE al layer 2 con n-gram 3 e 8 teste per ordine (base 33000), 1 blocco MTP.

| Componente | Parametri |
| --- | --- |
| Esperti MoE instradati | 70,78M |
| Tabella n-gram PLE | 21,18M |
| Embedding (condivisi con la testa) | 20,97M |
| Gated DeltaNet | 19,88M |
| Hyper-connections | 7,17M |
| Shared expert e router | 4,51M |
| Attenzione QSA | 2,62M |
| Proiezioni PLE | 2,07M |
| Indexer QSA | 0,82M |
| **Totale inferenza** | **149,99M** |
| MTP (solo training) | 13,21M |
| Attivi per token, unici | 75,73M |
| Attivi per token, contando i 3 giri | 180,30M |
| Export srotolato (GGUF modalità A) | 360,72M |

## 2. Correttezza

Comando: `python reference/test_ref.py` (risultati in `reference/results/tests.json`)

| Test | Risultato |
| --- | --- |
| Delta rule a chunk contro ricorrente (B 2, T 150, 3 teste) | Δ max 2,98·10⁻⁷ su output e stato finale |
| Modello completo, GDN chunk contro ricorrente | Δ max 1,26·10⁻⁶ sui logit |
| QSA contro attenzione densa con contesto sotto il budget | Δ max 0,0 |
| QSA sparsa (budget 16, blocchi da 4, contesto 96) | max 19 token per query = 16 + coda 3; righe dense finché il contesto è sotto il budget; causale |
| Loop 4 strati × 3 contro modello srotolato a 12 strati | Δ max 0,0; PLE solo sullo strato con indice 1 (layer 2) |
| Hash PLE vettoriale contro porting scalare del codice di llama.cpp | 0 differenze su 4.800 indici (300 token × 16 teste, 4 EOS) |
| Moltiplicatori hash × id massimo del vocabolario < 2⁶³ | vero: nessun overflow in int64 |
| Gradienti dalla loss LM | assenti solo su indexer (selezione hard top-k, come nel riferimento) e su `ple.norm_conv` al primo passo (la conv PLE parte da zero, come in Qwen4) |
| Gradienti dalla KL dell'indexer | presenti su tutti i pesi dell'indexer, MTP compreso |

## 3. Velocità su CPU della config da 150M

Comando: `python reference/bench_speed.py` (risultati in `reference/results/speed.json`). fp32, 2 thread, kernel PyTorch
di riferimento: numeri utili solo per confronti relativi.

| Giri R | Prefill di 512 token | Token/s |
| --- | --- | --- |
| 1 | 0,72 s | 708 |
| 2 | 1,38 s | 370 |
| 3 | 2,04 s | 251 |
| 4 | 2,66 s | 193 |

- Passo di training (256 token, R = 3, MTP, AdamW): 6,44 s, cioè 40 token/s. Picco di RAM: 5,7 GB.
- Loss iniziale 10,28 contro ln(32768) = 10,40: inizializzazione sana.
- Conclusione: il training richiede una GPU; la stima per il training completo è di circa 1,1–1,3 GFLOP per token.

## 4. Mini-ablation di linguaggio

Comando: `python reference/bench_tiny.py lm <variante> 250`. Modello a livello di byte su tinyshakespeare (90/10),
hidden 128, batch 8 × 128 token, 250 passi (256k token), AdamW 3·10⁻³, 1 seed, 1 thread.

| Variante | Strati logici | Parametri unici | Calcolo per token | Val, bit per carattere | Tempo |
| --- | --- | --- | --- | --- | --- |
| 4 strati, R = 1, senza PLE | 4 | 2,27M | 1,09M | 3,053 | 106 s |
| 4 strati, R = 1, con PLE | 4 | 2,61M | 1,17M | 2,808 | 129 s |
| 8 strati, R = 1, con PLE | 8 | 4,83M | 2,21M | 2,886 | 265 s |
| 4 strati, R = 3, con PLE | 12 | 2,61M | 3,25M | 3,059 | 328 s |
| 4 strati, R = 3, con PLE, init 1/√R | 12 | 2,61M | 3,25M | 3,054 | 349 s |

Loss di training (nat) ai passi 50 / 100 / 150 / 249:

| Variante | 50 | 100 | 150 | 249 |
| --- | --- | --- | --- | --- |
| 4 strati, R = 1, senza PLE | 3,18 | 2,45 | 2,23 | 2,03 |
| 4 strati, R = 1, con PLE | 2,95 | 2,26 | 1,96 | 1,84 |
| 8 strati, R = 1, con PLE | 3,08 | 2,35 | 2,06 | 1,89 |
| 4 strati, R = 3, con PLE | 3,26 | 2,59 | 2,20 | 2,05 |
| 4 strati, R = 3, init 1/√R | 3,18 | 2,49 | 2,25 | 2,02 |

Lettura:

- Il PLE riduce la val loss di 0,245 bit per carattere (−8%) con circa l'8% di calcolo in più: è il segnale
  più netto. Sul modello da 150M le proiezioni PLE pesano circa l'1% del calcolo per token.
- Con 256k token la profondità rallenta l'apprendimento, con o senza loop: anche 8 strati unici
  fanno peggio di 4. Il loop a 3 giri costa 2,8 volte il calcolo di R = 1 su questo modello e, a questo
  budget, non lo ripaga. Il test è troppo corto per un verdetto sul loop: va deciso in Fase 3.
- Scalare l'init di 1/√R non cambia il risultato finale.

## 5. Recall associativo (MQAR): non conclusivo

Comando: `python reference/bench_tiny.py mqar attn_3to1 800`. 16 coppie e 16 query, 8 strati, hidden 64.
Dopo 800 passi la variante 3:1 è al livello del caso: accuratezza 1,17% contro 0,78%, con loss
da 5,55 a 4,80 nat (ln 128 = 4,85). Le varianti 7:1 e solo GDN sono state interrotte: con questo
budget nessuna avrebbe imparato il compito. Il confronto dei rapporti va rifatto su GPU in Fase 3.

## 6. Limiti

- Niente GPU: kernel di riferimento lenti, modelli minuscoli, 1 seed.
- llama.cpp e Ollama non sono stati compilati né eseguiti qui: la compatibilità è verificata leggendo
  il loro codice (`qwen4exp.cpp`, `conversion/qwen4exp.py`) e con il porting dell'hash PLE. La prova
  sul runtime reale è il Gate G1 del prompt.
- Il modello di riferimento segue il codice ufficiale ma non è un sostituto: in Fase 1 l'agente
  deve verificare la parità con le classi `Qwen4Moe*` di transformers.
