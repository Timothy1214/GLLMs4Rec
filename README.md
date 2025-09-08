# GLLMs4Rec: Generative LLMs for Recommendation

This repo contains:
- **Classical/Neural baselines** with [RecBole] (ItemKNN, GRU4Rec, BERT4Rec).
- A **Generative LLM pipeline** that creates textual item IDs (DBS with T5), fine-tunes LLaMA with LoRA + ranking loss, and uses a **Trie-constrained decoder** for inference, plus evaluation (HR/NDCG/Hallucination/Diversity).

> Key scripts:
> - `Datasets.py` – build cleaned CSV and JSONL samples from raw Amazon-style data.
> - `Baseline Recommender.py` – run RecBole baselines and simple hyperparameter sweeps.
> - `GLLMs4Rec.py` – end‑to‑end generative pipeline (sampling → DBS IDs → LoRA fine‑tune → constrained decoding → evaluation).

## Repository layout
```
.
├─ Datasets.py
├─ Baseline Recommender.py
├─ GLLMs4Rec.py
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ LICENSE
├─ dataset/                 # generated RecBole datasets (.inter/.dataset) – ignored
├─ data/                    # raw jsonl files (not committed)
├─ models/                  # trained adapters/checkpoints (ignored)
├─ logs/                    # training logs (ignored)
└─ llama_models/            # local base models (ignored)
```

## Environment
Create a fresh environment and install deps:
```bash
conda create -n gllms4rec python=3.10 -y
conda activate gllms4rec
pip install -r requirements.txt
```

## Data preparation
Place your raw files under `data/`, e.g.:
```
data/
├─ Appliances.jsonl
└─ meta_Appliances.jsonl
```
Then run:
```bash
python Datasets.py
```
This produces `gllm_input_*.csv` and `gllm_samples_*.jsonl` files.

## Baselines (RecBole)
```bash
python "Baseline Recommender.py"
```
This script builds the RecBole `.inter` dataset, runs ItemKNN / GRU4Rec / BERT4Rec, and prints a results table.

## Generative pipeline (LLM)
Edit these variables inside `GLLMs4Rec.py` to match your setup:
- `path` (dataset suffix, e.g. `_Beauty`, `_Appliances`)
- `n_users` (sampling size for a quick run)
- `model_path` / `BASE_MODEL_PATH` (local LLaMA path)
- `model_dir` (local T5 path)
- optional: `K_SHOTS` for few‑shot ICL

Then run:
```bash
python GLLMs4Rec.py
```

### Outputs
- `item_generative_id_*` – textual item IDs (DBS)
- `lora_llama_rec_*` – LoRA adapter + tokenizer
- `llama_prefix_*.csv` – predictions with constrained decoding
- Printed metrics: HR@K, NDCG@K, Hallucination@K, Diversity@K

## Tips
- **Do not commit large artifacts** (datasets, models, checkpoints). The provided `.gitignore` already excludes them.
- If you need to store big files, consider Git LFS; otherwise keep them local.
- Ensure GPU + CUDA are available for `bitsandbytes` 4‑bit loading.

## How to run end‑to‑end
```bash
# 1) Prepare data
python Datasets.py

# 2) Baselines
python "Baseline Recommender.py"

# 3) Generative pipeline
python GLLMs4Rec.py
```

## License
MIT (see `LICENSE`).

---

If you find this useful, please star the repo.
