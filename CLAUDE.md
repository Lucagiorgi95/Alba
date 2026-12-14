# Alba: istruzioni permanenti per Claude Code

Alba-150M è un modello linguistico da circa 150M parametri con l'architettura di Qwen4 ridotta: Gated DeltaNet
e Qwen Sparse Attention in rapporto 3:1, MoE, embedding n-gram (PLE), hyper-connections e MTP. In più ha un loop
a pesi condivisi: 8 strati fisici applicati 3 volte. Deve girare in Ollama.

## A ogni sessione

1. Leggi `PROGRESS.md`: stato, decisioni prese, prossimo passo. Aggiornalo alla fine di ogni task.
2. Se l'utente non ti ha incollato `PROMPT.md`, leggilo prima di fare qualsiasi altra cosa: contiene missione,
   architettura, piano a fasi con gate, protocollo di benchmark e regole operative.

## Mappa della repo

- `PROMPT.md`: la specifica completa. Se una fonte ufficiale la contraddice, segui la fonte e annotalo in `PROGRESS.md`.
- `configs/alba-150m.yaml`: unica fonte di verità dell'architettura (149,99M parametri di inferenza).
- `reference/`: implementazione di riferimento validata (PyTorch puro, gira su CPU) e i suoi test.
  `python reference/test_ref.py` deve restare verde; `python reference/param_budget.py` dà il budget.
- `reports/`: un report per gate, più `validazione_preliminare.md` già fatto.
- `scripts/ollama/Modelfile`: template per Ollama.

## Regole che non si discutono

- Compatibilità con l'architettura `qwen4exp` di llama.cpp: nomi e semantica dei tensori come transformers
  `models/qwen4_moe`. Prima di qualsiasi training lungo passa il Gate G1 (export di un modello casuale fino a `ollama run`).
- Loop puro: stessi pesi a ogni giro, PLE solo al primo giro sullo strato 2, numero di giri fisso.
  L'export srotolato deve dare logit identici al modello con loop.
- Budget: 150M ± 1% di parametri di inferenza, MTP escluso. Se cambi la config, ricalcolalo.
- Nessun numero senza comando, commit e seed. Distingui sempre stime e misure, e riporta anche i fallimenti.
- Niente push, release, `ollama push` o upload senza il permesso esplicito dell'utente.
- Chiedi all'utente solo nei punti previsti dalla sezione 7 di `PROMPT.md`; per il resto decidi e annota.

## Ambiente

- Il PC dell'utente usa Windows. Per training, kernel Triton (flash-linear-attention) e build di llama.cpp
  usa WSL2 con Ubuntu o una GPU Linux; Ollama può restare su Windows.
- Dati, checkpoint e GGUF restano fuori da git (vedi `.gitignore`).
- Report e messaggi all'utente in italiano; codice, commenti e messaggi di commit in inglese.
