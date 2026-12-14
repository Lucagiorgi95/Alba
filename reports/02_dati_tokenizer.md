# Gate G2: dati e tokenizer

Data: 14–15 dicembre 2026. Macchina: istanza vast.ai, 64 core, 251 GB di RAM, RTX 4090 (la pipeline usa solo la CPU).

Riproduzione: `python -m alba_data all --workers 56` con `configs/data.yaml` (seed 0, `total_tokens: 5_000_000_000`).
I dati sono del commit `cc26d38`. Il report è stato rigenerato con `9d142e0` (`python -m alba_data report`), che
corregge solo il calcolo dei motivi di scarto (vedi «Incidenti»). Statistiche complete: `reports/g2/data_stats.json` e
`reports/g2/data_stats.md`; campioni: `reports/g2/samples.md`. Gli shard restano sull'istanza (`data/tokens/`, fuori da git).

## Esito

**Superato.** 4.999,8M token di training e 17,0M di validazione (1M per gruppo), 5.355.035 documenti.
Codice: 90,0% dei token (decisione dell'utente: almeno il 90%). Tutti i gruppi alla quota; C# ha 249,8M token
contro 250M (0,1% in meno), una differenza trascurabile.

## Token per fonte

| Gruppo | Fonte e licenza | Quota | Token train | Car./token | Token/parola |
| --- | --- | --- | --- | --- | --- |
| code-python | Stack v2 edu (`common-pile/stackv2_edu_filtered`), solo licenze aperte | 18% | 900,0M | 3,88 | 2,90 |
| code-javascript | idem | 9% | 450,0M | 3,90 | 2,80 |
| code-java | idem | 8% | 400,0M | 4,11 | 2,74 |
| code-cpp | idem | 7% | 350,0M | 3,52 | 2,86 |
| code-typescript | idem | 6% | 300,0M | 3,97 | 2,60 |
| code-markdown | idem | 6% | 300,0M | 3,67 | 2,09 |
| code-csharp | idem | 5% | 249,8M | 4,56 | 2,69 |
| code-go | idem | 5% | 250,0M | 3,38 | 2,60 |
| code-c | idem | 4% | 200,0M | 3,22 | 2,78 |
| code-rust | idem | 4% | 200,0M | 3,84 | 2,74 |
| code-php | idem | 4% | 200,0M | 3,74 | 3,31 |
| code-shell | idem | 3% | 150,0M | 3,14 | 2,86 |
| code-ruby | idem | 2% | 100,0M | 3,69 | 2,83 |
| code-swift | idem | 2% | 100,0M | 4,20 | 2,61 |
| opencodeinstruct | `nvidia/OpenCodeInstruct`, CC BY 4.0; solo esercizi con tutti i test superati | 7% | 350,0M | 3,33 | 2,26 |
| fineweb-edu | `HuggingFaceFW/fineweb-edu` `sample/10BT`, ODC-By; punteggio ≥ 3 | 6% | 300,0M | 3,97 | 1,55 |
| fineweb2-ita | `HuggingFaceFW/fineweb-2` `ita_Latn`, ODC-By; solo testi tecnici | 4% | 200,0M | 3,94 | 1,69 |

## Tokenizer

- BPE byte-level da 32.768 token, pre-tokenizer di Qwen3.5, token speciali `<|endoftext|>` = 0 (EOS e azzeramento
  dell'hash PLE), `<|im_start|>` = 1, `<|im_end|>` = 2. Addestrato su 1,5 miliardi di caratteri campionati dal mix.
- `tokenizer/alba-code/` (in git), SHA-256 di `tokenizer.json`: `cb91169a…0bfcc`, uguale a quello registrato nel
  manifest degli shard.
- Fertilità per lingua naturale: 1,55 token per parola in inglese, 1,69 in italiano. Sul codice si va da 3,1 caratteri
  per token (Shell, C) a 4,6 (C#); la media pesata è circa 3,8.

## Controllo di decontaminazione

- Indice: 13-gram di parole da HumanEval, MBPP (tutti gli split) e MultiPL-E per 11 linguaggi: 1138 problemi,
  242.097 n-gram, 240.297 tenuti. Scartati 1800 n-gram presenti in più di 2 problemi (boilerplate) e 184.385
  finestre con meno di 5 parole informative (sequenze di numeri, cicli comuni: la causa dei falsi positivi della
  prima versione).
- Documenti rimossi perché sovrapposti ai benchmark: **1838** in tutto. 1292 vengono da OpenCodeInstruct
  (0,07% dei letti), 320 da Python, da 1 a 31 negli altri linguaggi, 0 nei testi.
- Verifica manuale fatta in Fase 2 su 3000 esercizi: i casi rimasti sono veri quasi-duplicati (per esempio la
  conversione in numeri romani, MBPP 958).

## Filtri e deduplicazione

- Codice: scartati i file generati o vendor (fino a 38.873 in TypeScript), troppo corti o lunghi, con righe
  anomale.
- OpenCodeInstruct: 1.190.524 esercizi su 1.876.040 letti scartati per test non tutti superati.
- Italiano: su 10.442.286 testi letti nel completamento a 5B ne passa lo 0,27%; il resto viene scartato come
  non tecnico.
- Duplicati esatti: 4293 in tutto (4031 in OpenCodeInstruct). Quasi duplicati (MinHash, 5-gram, soglia ~0,8):
  151.900, di cui 138.459 in OpenCodeInstruct (20% degli esercizi: varianti generate dello stesso problema). Nei
  linguaggi lo 0,1–0,5%.

## Campioni

`reports/g2/samples.md` contiene due estratti per gruppo. Letti a mano:
- il codice è codice reale di progetto, con header di licenza dove c'erano;
- gli esercizi OpenCodeInstruct hanno enunciato con esempi e soluzione commentata (i test, in coda, sono tagliati negli estratti);
- i testi italiani sono tecnici: documentazione, guide e articoli di informatica.

## Incidenti e limiti

- **Statistiche dell'italiano incomplete.** Un primo completamento da 4B a 5B è stato interrotto e ripreso (vedi
  `PROGRESS.md`). Le statistiche del primo passaggio dell'italiano (116.945 documenti, 900,0M caratteri) sono
  state ricostruite dai file già scritti, ma i contatori dei filtri di quel passaggio sono persi. Per l'italiano,
  «letti» e i motivi di scarto riguardano solo il completamento: 10,4M testi letti per 28.577 documenti tenuti.
- **Contatore fittizio di scarto.** Lo scostamento di ripresa (`skip`) finiva nei motivi di scarto; corretto in
  `9d142e0` prima di generare questo report.
- **Tasso di passaggio dell'italiano più basso della stima.** Nel completamento il filtro tecnico tiene lo 0,27%
  dei testi, contro lo 0,79–0,95% misurato in Fase 2 su campioni di 15–20k documenti. Probabilmente i file
  successivi di FineWeb-2 hanno meno testi tecnici; è una stima, non verificata.
- **Niente matematica e niente Wikipedia.** Mancano rispetto al mix di default della spec, per decisione
  dell'utente: dati quasi solo codice.
