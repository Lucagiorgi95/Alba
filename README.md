# Alba

Alba-150M è un modello linguistico sperimentale da circa 150 milioni di parametri. Riprende in scala ridotta
l'architettura di Qwen4: strati Gated DeltaNet e Qwen Sparse Attention in rapporto 3:1, mixture-of-experts,
embedding n-gram, hyper-connections e multi-token prediction. In più usa un loop: 8 strati fisici applicati
3 volte con gli stessi pesi. L'obiettivo è farlo girare in Ollama.

## Stato

Specifica, config e implementazione di riferimento sono pronte; il training non è ancora iniziato.
Dettagli in `PROGRESS.md`.

## Come iniziare

1. Apri questa cartella in un terminale e avvia Claude Code.
2. Incolla il contenuto di `PROMPT.md`, oppure scrivi: «Leggi PROMPT.md e inizia dalla Fase 0».

## Struttura

| Percorso | Contenuto |
| --- | --- |
| `PROMPT.md` | Missione, architettura, piano a fasi, protocollo di benchmark |
| `CLAUDE.md` | Regole che Claude Code legge a ogni sessione |
| `PROGRESS.md` | Stato del lavoro e decisioni |
| `configs/alba-150m.yaml` | Config dell'architettura, unica fonte di verità |
| `reference/` | Implementazione di riferimento, test e benchmark |
| `reports/` | Report dei benchmark per fase |
| `scripts/ollama/Modelfile` | Template per Ollama |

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

Da definire.
