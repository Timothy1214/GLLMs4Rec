# GLLMs4Rec: Generative LLMs for Recommendation

This repo provides:
- **Classical/Neural baselines** with RecBole (ItemKNN, GRU4Rec, BERT4Rec).
- A **Generative LLM pipeline** that builds textual item IDs (DBS with T5), fine-tunes LLaMA via **LoRA + ranking loss**, and uses a **Trie-constrained decoder** for inference, with metrics including **HR**, **NDCG**, **Hallucination Rate**, and **Diversity**.

> **Key scripts**
> - `Datasets.py` — build cleaned CSV / JSONL samples from raw Amazon-style data.
> - `Baseline Recommender.py` — run RecBole baselines and simple hyperparameter sweeps.
> - `GLLMs4Rec.py` — end-to-end generative pipeline (sampling → DBS IDs → LoRA fine-tune → constrained decoding → evaluation).

---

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

---

## Datasets (Amazon Reviews 2023)

Source: https://amazon-reviews-2023.github.io  
We use the following categories:
- **All_Beauty**
- **Appliances**
- **Digital_Music**

> ⚠️ Do **not** commit raw data. Keep datasets in `data/` (ignored via `.gitignore`).

### Option A — Hugging Face `datasets` (recommended; no extra scripts)
```bash
pip install datasets
python - <<'PY'
from datasets import load_dataset
import json, os
CATS = ["All_Beauty","Appliances","Digital_Music"]
os.makedirs("data", exist_ok=True)
for c in CATS:
    # Reviews
    ds = load_dataset("McAuley-Lab/Amazon-Reviews-2023", f"raw_review_{c}", split="full", trust_remote_code=True)
    with open(f"data/{c}.jsonl","w",encoding="utf-8") as f:
        for ex in ds:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    # Metadata
    mds = load_dataset("McAuley-Lab/Amazon-Reviews-2023", f"raw_meta_{c}", split="full", trust_remote_code=True)
    with open(f"data/meta_{c}.jsonl","w",encoding="utf-8") as f:
        for ex in mds:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
print("Downloaded: All_Beauty / Appliances / Digital_Music -> data/")
PY
```

### Option B — Manual download from the official site
Download the **review** and **metadata** JSONL files for each category from the official site and place them under:
```
data/
├─ All_Beauty.jsonl
├─ Appliances.jsonl
├─ Digital_Music.jsonl
├─ meta_All_Beauty.jsonl
├─ meta_Appliances.jsonl
└─ meta_Digital_Music.jsonl
```

### After downloading
Set the dataset suffix and paths in your scripts (examples):
- `path` → `_All_Beauty` / `_Appliances` / `_Digital_Music`
- `file_review` → e.g., `data/All_Beauty.jsonl`

---

## Environment

```bash
conda create -n gllms4rec python=3.10 -y
conda activate gllms4rec
pip install -r requirements.txt
```

---

## Data preparation

```bash
python Datasets.py
```
This produces `gllm_input_*.csv` and `gllm_samples_*.jsonl`.

---

## Baselines (RecBole)

```bash
python "Baseline Recommender.py"
```
This script builds the RecBole `.inter` dataset, runs **ItemKNN / GRU4Rec / BERT4Rec**, and prints a results table (HR@K / NDCG@K).

---

## Generative pipeline (LLM)

Edit these variables inside `GLLMs4Rec.py` to match your setup:

- `path` (dataset suffix, e.g. `_All_Beauty`, `_Appliances`, `_Digital_Music`)
- `n_users` (sampling size for a quick run)
- `model_dir` (local T5 path, e.g. `./t5-base-local`)
- `model_path` / `BASE_MODEL_PATH` (local LLaMA path, e.g. `./llama_models/llama-3-8b-hf`)
- optional: `K_SHOTS` for few-shot ICL

Run:
```bash
python GLLMs4Rec.py
```

### Outputs
- `item_generative_id_*` — textual item IDs (DBS)
- `lora_llama_rec_*` — LoRA adapter + tokenizer
- `llama_prefix_*.csv` — predictions with constrained decoding
- Printed metrics: **HR@K, NDCG@K, Hallucination@K, Diversity@K**

---

## Tips

- **Do not commit large artifacts** (datasets, models, checkpoints). The provided `.gitignore` already excludes them.
- Ensure GPU + CUDA are available for 4-bit loading with `bitsandbytes`.
- On Windows, keep the quotes around `"Baseline Recommender.py"` when invoking via CLI.
- If you need to share large artifacts, prefer GitHub Releases or external storage rather than committing to the repo.

---

## License

MIT (see `LICENSE`).

---

If you find this useful, please consider starring the repo.
