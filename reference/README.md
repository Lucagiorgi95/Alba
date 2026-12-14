# reference/

Implementazione di riferimento di Alba-150M in PyTorch puro, con i test e i benchmark della validazione
preliminare (`reports/validazione_preliminare.md`). Segue il codice ufficiale di Qwen4: transformers
`models/qwen4_moe` e llama.cpp `src/models/qwen4exp.cpp` (commit 45ada8cc, 14 dicembre 2026).

Serve a validare design e budget, non ad addestrare: usa kernel lenti (delta rule a chunk in PyTorch,
QSA con maschera densa) e gira anche su CPU. Il codice di training va in `alba/` (Fase 1 di `PROMPT.md`)
e deve restare numericamente coerente con questo riferimento.

## File

| File | Cosa fa |
| --- | --- |
| `alba_ref.py` | Modello, `load_config()` per `configs/alba-150m.yaml`, `unroll()` per l'export srotolato, `param_report()` per il budget |
| `test_ref.py` | Test di correttezza: GDN chunk contro ricorrente, QSA contro densa, loop contro srotolato, hash PLE contro llama.cpp, gradienti, budget, YAML |
| `param_budget.py` | Budget dei parametri, anche per varianti (`num_loops=2 num_experts=20`) |
| `bench_speed.py` | Latenza di prefill per R = 1..4 e passo di training su CPU |
| `bench_tiny.py` | Mini-ablation: LM a byte su tinyshakespeare e recall associativo MQAR |
| `results/` | Risultati JSON riportati nel report di validazione |

## Comandi

Dalla radice della repo (su Linux/WSL usa `python3`):

```bash
pip install -r reference/requirements.txt
python reference/test_ref.py            # circa 5 secondi
python reference/param_budget.py
python reference/bench_speed.py         # circa 30 secondi, 6 GB di RAM
python reference/bench_tiny.py lm L4_R1_PLE 250        # serve reference/data/tinyshakespeare.txt
python reference/bench_tiny.py mqar attn_3to1 800
```

Il dataset per `bench_tiny.py lm` va scaricato in `reference/data/tinyshakespeare.txt` da
https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
(la cartella `data/` è esclusa da git). Ogni run sovrascrive il JSON corrispondente in `results/`.
