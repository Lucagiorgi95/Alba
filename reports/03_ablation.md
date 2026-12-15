# Gate G3: ablation a scala ridotta

Data: 15 dicembre 2026, dalle 00:00 alle 23:14 UTC (circa 8,5 ore perse per la caduta del primo host).
Macchine: due istanze vast.ai con RTX 4090 24 GB. Software uguale su entrambe: torch 2.14.1+cu132, triton 3.8.0,
flash-linear-attention 0.6.1.

Riproduzione: `python scripts/ablations.py run`, poi `python scripts/ablations.py summary`. Config in
`configs/ablations.yaml` e `configs/train.yaml`. Dati: gli shard del Gate G2 (commit `cc26d38`). Tabella
generata: `reports/g3/ablations.md` e `reports/g3/ablations.json`.

Codice per run:
- tutti i run di base e r1-s0 fino al passo 608: commit `cc26d38` e `9d142e0`;
- il resto: commit `d7219b4`.

Fra questi commit cambia solo `alba_data/pipeline.py`, cioè il report dei dati; il codice di training e le config
sono identici (verificato con `git diff cc26d38 d7219b4 -- alba configs scripts/ablations.py`).

## Impostazione

**Proxy.** Stessa architettura del modello pieno con hidden 256: 34,0M parametri, di cui 25,6M escludendo
l'embedding dei token. La base ha:
- loop R = 3;
- GDN e QSA in rapporto 3:1;
- PLE da 33k sullo strato 2;
- MoE 16 × top-4;
- MTP.

**Training.** 200M token per run, batch di 262.144 token, 762 passi, contesto 4096. Schedule WSD con LR 2e-3,
Muon + AdamW, bf16.

**Valutazione.** Cross-entropy sullo stesso insieme di validazione per tutti i run: 8 finestre da 4096 token per
ciascuno dei 17 gruppi, cioè 557k token. «Val loss» è la media sui gruppi; più bassa è, meglio è.
Le colonne «codice» e «testo» sono le medie sui gruppi di codice e su FineWeb-Edu e FineWeb-2 italiano.

**Riduzioni rispetto alla specifica.** La spec chiede 1–2B token per run e 3 seed: qui 200M token, e 3 seed solo
su R = 3 contro R = 1. Motivazione e scelte escluse in `PROGRESS.md`, «Fase 3 ridotta».

## Risultati (misure)

| Variante | Seed | Token | PFLOP | Val loss | Codice | Testo | Token/s (mediana) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base (R = 3) | 0, 1, 2 | 200M | 53 | **2,0864 ± 0,0041** | 1,8340 | 3,9796 | 41.213 |
| r1 (R = 1, stessi token) | 0, 1, 2 | 200M | 32 | 2,1133 ± 0,0030 | 1,8620 | 3,9975 | 80.794 |
| r1-compute (R = 1, stesso calcolo) | 0 | 328M | 53 | **1,9868** | 1,7442 | 3,8061 | 80.824 |
| ratio-7to1 | 0 | 200M | 53 | 2,0904 | 1,8389 | 3,9765 | 41.471 |
| no-ple | 0 | 200M | 52 | 2,1038 | 1,8509 | 4,0003 | 41.594 |
| no-mtp | 0 | 200M | 41 | 2,0783 | 1,8282 | 3,9543 | 48.189 |

- La deviazione standard è fra i seed.
- I PFLOP sono stimati come 6 × token × (parametri attivi del tronco × R + testa LM + MTP); funzione
  `flops_per_token` di `scripts/ablations.py`.

**Val loss per singolo seed:**

| Run | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| base | 2,0895 | 2,0818 | 2,0878 |
| r1 | 2,1167 | 2,1111 | 2,1119 |

**Per gruppo (media dei seed dove ce ne sono 3):**

| Variante | Python | Italiano (FineWeb-2) | Inglese (FineWeb-Edu) |
| --- | --- | --- | --- |
| base | 1,798 | 3,859 | 4,101 |
| r1 | 1,826 | 3,876 | 4,119 |
| r1-compute | 1,712 | 3,683 | 3,929 |
| ratio-7to1 | 1,797 | 3,847 | 4,106 |
| no-ple | 1,806 | 3,873 | 4,128 |
| no-mtp | 1,791 | 3,828 | 4,081 |

**Memoria di picco:** base 13,0–14,8 GiB, no-mtp 9,7 GiB, r1 9,2–10,8 GiB.

## Lettura

### 1. Loop: R = 3 non batte R = 1 a pari calcolo

- **A pari token, R = 3 vince di 0,027.** È circa 7 volte la deviazione fra i seed, e vale su tutti i gruppi.
- **A pari calcolo, R = 1 vince di 0,100.** Con gli stessi 53 PFLOP vede 328M token invece di 200M. Vince su tutti
  i gruppi: Python −0,086, italiano −0,176, inglese −0,171.
- **La condizione della spec è scattata.** La spec chiede di portare i numeri all'utente prima del pretraining se
  R = 3 non batte R = 1 a pari calcolo. Questa decisione spetta all'utente.

Stime e limiti di questa lettura:
- **Sul proxy R = 3 costa 1,65 volte R = 1 per token; sul modello pieno circa 2,4 volte.** Sul proxy testa e MTP
  pesano di più. A scala piena, quindi, il vantaggio di R = 1 a pari calcolo dovrebbe crescere, non ridursi (stima).
- **La val loss a 200M token non misura il ragionamento.** È possibile che i benefici del loop compaiano solo più
  avanti nel training, o solo in compiti di ragionamento. Non abbiamo una suite downstream: a questa scala
  HumanEval è a zero.
- **Varianti non provate:**
  - R = 2;
  - loop solo sul nucleo centrale, con strati iniziali e finali non condivisi (l'alternativa della spec);
  - init 1/√R;
  - un LR scelto apposta per R = 3.
- **Throughput.** R = 1 si addestra a circa il doppio dei token al secondo (80,8k contro 41,2k) e in inferenza fa
  un terzo dei passaggi per token.
- **Budget dei parametri.** Il budget dei 150M non cambia con R, perché i pesi sono condivisi.

### 2. PLE: si tiene

- Senza PLE la val loss sale di 0,017, circa 4 volte la deviazione fra i seed della base.
- Peggiora su tutti i gruppi.
- Il costo di calcolo è trascurabile (52 contro 53 PFLOP).
- Un solo seed.

È coerente con la mini-ablation su CPU dell'Allegato A. Nessun cambiamento alla spec.

### 3. Rapporto 7:1: nessun vantaggio, resta 3:1

- 2,0904 contro 2,0864: +0,004, cioè dentro la variabilità fra i seed.
- Throughput uguale a 4096 token di contesto.
- Un solo seed.

Resta il rapporto 3:1 della spec.

### 4. MTP: a questa scala non aiuta

- Senza MTP la val loss scende di 0,008, circa 2 deviazioni standard: è un segnale debole, con un solo seed.
- Il training è più veloce del 17% (48,2k contro 41,2k token/s) e usa 4 GiB di memoria in meno.
- Nella spec l'MTP è solo una loss ausiliaria: non si esporta («per un 150M non serve»).
- Toglierlo cambia la loss della spec (CE + 0,3 × MTP), quindi la decisione spetta all'utente.
- A scala piena il risparmio sarebbe minore del 17%, perché il blocco MTP pesa meno rispetto al tronco (stima).

## Esito

**G3 completato; decisione dell'utente richiesta** su due punti che cambiano la specifica:
1. il numero di giri del loop: R = 3 come da spec, oppure R = 1;
2. l'MTP nel pretraining.

PLE e rapporto 3:1 restano come da spec.

## Incidenti

**Primo host (`212.83.33.54`).**
- È caduto alle 00:44:51 UTC con base-s0 al passo 450 ed è tornato alle 09:19 UTC dopo un riavvio.
- base-s0 è ripartita dal checkpoint `step_000456.pt` alle 09:24:45 UTC.
- Il checkpoint contiene ottimizzatore, dataloader e RNG.

**Secondo guasto dello stesso host, alle 13:18 UTC.**
- Le ablation sono state spostate su una nuova istanza (`80.81.2.193`).
- Dati e checkpoint sono stati ricaricati e verificati con sha256; i test su CUDA hanno dato 46 passati.
- r1-s0 è ripartita dal checkpoint `step_000608.pt`: le righe di `train.jsonl` dopo il passo 608 sono state tolte.
- r1-s0 è il seed peggiore di r1 (2,1167 contro 2,1111 e 2,1119): +0,005, entro circa 2 deviazioni standard.

**Backup.** Tutti i log e i checkpoint finali sono in `F:\Alba-backup`, copiati da `scripts/remote_sync.py`;
l'ultima copia è delle 23:19 UTC, dopo la fine.

**Fine dell'istanza.** Alle 23:20 UTC la seconda istanza rifiutava la chiave ssh. Il riepilogo è stato calcolato
sul PC dai `.jsonl` del backup.
