# Stato di Alba

Ultimo aggiornamento: 14 dicembre 2026, preparazione della repo prima dell'avvio di Claude Code.

## Fatto

- Specifica e piano di lavoro: `PROMPT.md`.
- Config verificata: `configs/alba-150m.yaml`, 149,99M parametri di inferenza (MTP da 13,21M a parte).
- Implementazione di riferimento e test: `reference/`, tutti i test superati su CPU.
- Validazione preliminare: `reports/validazione_preliminare.md`.

## Decisioni già prese

- Rapporto 3 GDN : 1 QSA, come Qwen4. "33 strati" è stato letto come 3:1; resta configurabile.
- 150M = modello di inferenza completo; il modulo MTP serve solo in training ed è escluso dal conto.
- Export in modalità A: loop srotolato in un GGUF `qwen4exp` standard, senza patch a llama.cpp o Ollama.
- Nome del modello: Alba (in Ollama: `alba`).

## Da decidere con l'utente (Fase 0)

- Lingue: default italiano + inglese.
- Budget di tempo o di token per il pretraining.
- Hardware per il training: GPU locale con WSL2, oppure GPU cloud.
- Licenza del codice e dei pesi, e se pubblicare.

## Punti aperti dalla validazione

- Il beneficio del loop non è dimostrato a scala minima: va deciso con le ablation della Fase 3.
- Il confronto fra rapporti 3:1, 7:1 e solo GDN su MQAR non è conclusivo: da rifare su GPU in Fase 3.
- llama.cpp e Ollama non sono ancora stati eseguiti sul modello: è il Gate G1.

## Prossimo passo

Fase 0 di `PROMPT.md`: audit dell'ambiente, domande all'utente, Gate G0 (`reports/00_ambiente.md`).
