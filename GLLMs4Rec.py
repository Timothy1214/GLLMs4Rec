#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# !pip install torch==2.1.2
# !pip install transformers==4.39.3
# !pip install peft==0.11.1
# !pip install datasets==2.18.0
# !pip install accelerate==0.28.0
# !pip install bitsandbytes==0.43.1
# !pip install sentencepiece
# !pip install bitsandbytes accelerate peft transformers


# In[ ]:


import torch
import transformers
import peft
import datasets
import accelerate
import bitsandbytes


# In[ ]:


path = "_Beauty"
n_users = 200


# In[ ]:


# ============================================================
# Stage 0: Data Sampling
# ============================================================
import pandas as pd

# Step 1: Load the full dataset
df = pd.read_csv(f'gllm_input{path}.csv')
print(f"[Stage 0] Sampled data shape: {df.shape}")

# Step 2: Sample data (randomly select n_users users, note: this refers to the number of users, not rows)
sample_user_ids = df['user_id'].drop_duplicates().sample(n=n_users, random_state=42)
sample_df = df[df['user_id'].isin(sample_user_ids)].reset_index(drop=True)

# Step 3: Save the sampled data to a new file
sample_df.to_csv(f'gllm_input_{n_users}users{path}.csv', index=False)

print(f"[Stage 0] Sampled data shape: {sample_df.shape} → saved to gllm_input_{n_users}users{path}.csv")


# In[ ]:


# ============================================================
# Stage 1: DBS – Generate Unique Textual IDs
# ============================================================
import re, os, torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

input_file = f'gllm_input_{n_users}users{path}.csv'
output_file = f'item_plain_text_{n_users}users{path}.txt'

# Build a mapping from item ASIN to concatenated textual description
df = pd.read_csv(input_file)
item_desc_map = {}
for _, row in df.iterrows():
    asin = str(row['parent_asin']).strip()
    title = str(row['title']).strip() if pd.notnull(row['title']) else ''
    details = str(row['details']).strip() if pd.notnull(row['details']) else ''
    desc = ', '.join([title, details]).strip(', ')
    if asin and desc:
        item_desc_map[asin] = desc

# Save plain text descriptions
with open(output_file, 'w', encoding='utf-8') as f:
    for asin, desc in item_desc_map.items():
        f.write(f"{asin} {desc}\n")
print(f"[Stage 1] {len(item_desc_map)} items written to {output_file}")

# Load local T5 model
model_dir = "./t5-base-local"
tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
model_gen = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True).cuda()

# Load text items into memory
item_texts = {}
with open(output_file, 'r', encoding='utf-8') as f:
    for line in f:
        iid, text = line.strip().split(' ', 1)
        item_texts[iid] = text

# Initialize ID mapping and set of used IDs
item_id_map, id_set = {}, set()
out_file = f'item_generative_id_{n_users}users{path}.txt'
if os.path.exists(out_file):
    with open(out_file, 'r', encoding='utf-8') as f:
        for line in f:
            iid, gen_id = line.strip().split(' ', 1)
            item_id_map[iid] = gen_id
            id_set.add(gen_id)

# Generate unique textual IDs using beam search and diversity penalties
model_gen.eval()
to_generate = [(iid, text) for iid, text in item_texts.items() if iid not in item_id_map]
for idx, (iid, text) in enumerate(tqdm(to_generate)):
    found, dp, min_l = False, 1.0, 1
    while not found:
        inputs = tokenizer([text], max_length=128, truncation=True, return_tensors="pt").to('cuda')
        outputs = model_gen.generate(**inputs, num_beams=10, num_beam_groups=10, do_sample=False,
                                     min_length=min_l, max_length=min_l+10,
                                     diversity_penalty=dp, num_return_sequences=10)
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for out in decoded:
            tags = re.findall(r'\b\w+\b', out)
            gen_id = ' '.join(tags)
            if gen_id not in id_set and gen_id.strip():
                item_id_map[iid] = gen_id
                id_set.add(gen_id)
                found = True
                break
        dp += 1
        if dp >= 10:
            min_l += 10
            dp = 1.0
    if (idx+1) % 100 == 0 or (idx+1) == len(to_generate):
        with open(out_file, 'w', encoding='utf-8') as f:
            for k, v in item_id_map.items():
                f.write(f"{k} {v}\n")
print(f"[Stage 1] Generated {len(item_id_map)} unique text IDs → {out_file}")


# In[ ]:


# ============================================================
# Stage 2: Construct Training Data (instruction/context/target)
# ============================================================
import pandas as pd
import json

# Step 1: Load DBS-generated textual ID mapping
asin2id = {}
with open(f'item_generative_id_{n_users}users{path}.txt', 'r', encoding='utf-8') as f:
    for line in f:
        asin, text_id = line.strip().split(' ', 1)
        asin2id[asin] = text_id

# Step 2: Load sampled data and preprocess
df = pd.read_csv(f"gllm_input_{n_users}users{path}.csv")
df = df.dropna(subset=['user_id', 'parent_asin', 'title', 'text', 'details', 'timestamp'])
df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
df = df.dropna(subset=['timestamp'])

# Step 3: Construct samples (ordered by timestamp)
def construct_samples(df, context_len=2):
    samples = []
    for uid, user_df in df.groupby("user_id"):
        user_df = user_df.sort_values("timestamp")
        records = user_df.to_dict(orient="records")
        if len(records) <= context_len:
            continue
        for i in range(len(records) - context_len):
            context_items = records[i:i + context_len]
            target_item = records[i + context_len]
            context_text = ""
            for item in context_items:
                context_text += f"[Product]\nTitle: {item['title']}\nReview: {item['text']}\nDetails: {item['details']}\n\n"
            target_text_id = asin2id.get(target_item["parent_asin"], "")
            if not target_text_id:
                continue
            samples.append({
                "instruction": "Given the user's product history and reviews, recommend the next product (by item textual ID).",
                "context": context_text.strip(),
                "target": target_text_id
            })
    return samples

# Step 4: Build and save training samples
train_samples = construct_samples(df, context_len=2)
with open(f"train_gllm_lora_{n_users}users{path}.jsonl", "w", encoding="utf-8") as f:
    for s in train_samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

print(f"[Stage 2] Training samples: {len(train_samples)} → saved to train_gllm_lora_{n_users}users{path}.jsonl")


# In[ ]:


# ============================================================
# Stage 3: LLaMA Fine-tuning (LoRA + Ranking Loss)
# ============================================================
import json, torch, math, numpy as np
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          TrainingArguments, Trainer,
                          DataCollatorForLanguageModeling, BitsAndBytesConfig)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Step 1: Load training data
with open(f"train_gllm_lora_{n_users}users{path}.jsonl", "r", encoding="utf-8") as f:
    data = [json.loads(l) for l in f]
dataset = Dataset.from_list(data)

# Step 2: Model and tokenizer
model_path = "./llama_models/llama-3-8b-hf"
bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype="float16")

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
tokenizer.add_special_tokens({'additional_special_tokens': ['<|answer|>']})
tokenizer.pad_token = tokenizer.eos_token
tokenizer.truncation_side = "left"

model = AutoModelForCausalLM.from_pretrained(model_path,
                                             quantization_config=bnb_cfg,
                                             device_map="auto")
model.resize_token_embeddings(len(tokenizer))
model = prepare_model_for_kbit_training(model)

# Step 3: LoRA configuration
lora_cfg = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "o_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_cfg)

# Step 4: Build samples
answer_tok = tokenizer.convert_tokens_to_ids('<|answer|>')

def preprocess(ex):
    # 1) Compose the prompt
    prompt = f"{ex['instruction']}\n\n{ex['context']}\n\n<|answer|>"
    full_text = f"{prompt} {ex['target']}"
    tok = tokenizer(full_text, truncation=True, padding="max_length",
                    max_length=512)

    # 2) Build labels: copy input_ids, then mask prompt part with -100
    labels = tok["input_ids"].copy()
    try:
        anchor_pos = labels.index(answer_tok)         
    except ValueError:
        return None
    for i in range(anchor_pos + 1):                   
        labels[i] = -100
    tok["labels"] = labels
    return tok

tokenized = dataset.map(preprocess, remove_columns=dataset.column_names)

# Step 5: Training arguments
training_args = TrainingArguments(
    output_dir=f"./lora_llama_rec_{n_users}users{path}",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=4,
    learning_rate=5e-5,
    logging_dir="./logs",
    logging_steps=20,
    save_strategy="epoch",
    save_total_limit=1,
    fp16=True,
    report_to="none"
)

# Step 6: Custom Trainer with ranking loss
class RankTrainer(Trainer):
    def __init__(self, margin=0.2, rank_weight=0.3, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.margin = margin
        self.rank_weight = rank_weight
        self.rank_loss = torch.nn.MarginRankingLoss(margin=margin)

    def compute_loss(self, model, inputs, return_outputs=False):
        outputs = model(**inputs)
        ce_loss = outputs.loss
        logits = outputs.logits  
        labels = inputs["labels"]
        # Locate the first non -100 position (the first token of the target ID)
        target_pos = (labels != -100).float().argmax(dim=1)
        batch_idx  = torch.arange(labels.size(0), device=labels.device)
        target_ids = labels[batch_idx, target_pos]            # positive token id
        score_pos  = logits[batch_idx, target_pos, target_ids]

        # Choose the highest-probability negative (non-target)
        top2_scores, top2_ids = logits[batch_idx, target_pos].topk(2, dim=-1)
        neg_ids  = torch.where(top2_ids[:, 0] == target_ids, top2_ids[:, 1], top2_ids[:, 0])
        score_neg = logits[batch_idx, target_pos, neg_ids]

        rank_loss = self.rank_loss(score_pos.unsqueeze(1),
                                   score_neg.unsqueeze(1),
                                   torch.ones_like(score_pos).unsqueeze(1))
        total_loss = ce_loss + self.rank_weight * rank_loss
        return (total_loss, outputs) if return_outputs else total_loss

# Step 7: Train
trainer = RankTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    tokenizer=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
trainer.train()

# Step 8: Save artifacts
model.save_pretrained(f"./lora_llama_rec_{n_users}users{path}")
tokenizer.save_pretrained(f"./lora_llama_rec_{n_users}users{path}")
print(f"[Stage 3] LoRA + Rank fine-tuned model saved to ./lora_llama_rec_{n_users}users{path}")


# In[ ]:


# ============================================================
# Stage 4: Build prefix_allowed_tokens_fn (Trie-based)
# ============================================================
from transformers import AutoTokenizer
import torch

# Step 1: Load tokenizer and add a custom anchor token
tokenizer = AutoTokenizer.from_pretrained(f"./lora_llama_rec_{n_users}users{path}", use_fast=False)
special_token = "<|answer|>"
tokenizer.add_special_tokens({'additional_special_tokens': [special_token]})
answer_anchor = tokenizer.encode(special_token, add_special_tokens=False)

# Step 2: Trie structure
class Trie:
    def __init__(self):
        self.root = {}
    def insert(self, tokens):
        node = self.root
        for t in tokens:
            node = node.setdefault(t, {})
    def get(self, prefix):
        node = self.root
        for t in prefix:
            if t in node:
                node = node[t]
            else:
                return []
        return list(node.keys())

# Step 3: Build valid textual ID token sequences
trie = Trie()
valid_ids = set()
with open(f"item_generative_id_{n_users}users{path}.txt", "r", encoding="utf-8") as f:
    for line in f:
        asin, text_id = line.strip().split(' ', 1)
        token_ids = tokenizer.encode(text_id, add_special_tokens=False)
        if token_ids:
            trie.insert(token_ids)
            valid_ids.add(text_id)

# Step 4: Define prefix_allowed_tokens_fn
def prefix_allowed_tokens_fn(batch_id, input_ids):
    input_ids = input_ids.tolist()
    try:
        answer_start = next(i for i in range(len(input_ids))
                            if input_ids[i:i+len(answer_anchor)] == answer_anchor)
        id_prefix = input_ids[answer_start + len(answer_anchor):]
    except StopIteration:
        return list(range(tokenizer.vocab_size))  
    ids = trie.get(id_prefix)
    return ids if ids else [tokenizer.eos_token_id]  

print("[Stage 4] prefix_allowed_tokens_fn is ready for the generate step (<|answer|> anchor)")


# In[ ]:


# ============================================================
# Stage 5: Inference to Generate Recommendations (prefix-constrained)
# ============================================================
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# Step 1: Load data and mappings
df = pd.read_csv(f"gllm_input_{n_users}users{path}.csv")
with open(f"item_generative_id_{n_users}users{path}.txt", "r", encoding="utf-8") as f:
    asin2id = dict(line.strip().split(' ', 1) for line in f)

# Step 2: Build a leave-one-out test set
test_samples = []
for uid, group in df.groupby("user_id"):
    group = group.sort_values("timestamp")
    if len(group) < 2: continue
    history = group.iloc[:-1]
    target = group.iloc[-1]
    history_str = ""
    for _, row in history.iterrows():
        history_str += f"[Product]\nTitle: {row['title']}\nReview: {row['text']}\nDetails: {row['details']}\n\n"
    target_id = asin2id.get(str(target["parent_asin"]), "")
    if target_id:
        test_samples.append({
            "user_id": uid,
            "history_prompt": history_str.strip(),
            "target_text_id": target_id
        })

test_df = pd.DataFrame(test_samples)

# Step 3: Load the LoRA model and tokenizer (add <|answer|>)
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained(f"./lora_llama_rec_{n_users}users{path}", use_fast=False)
tokenizer.add_special_tokens({'additional_special_tokens': ['<|answer|>']})
model = AutoModelForCausalLM.from_pretrained(
    f"./lora_llama_rec_{n_users}users{path}",
    quantization_config=bnb_config,
    device_map="auto"
)
model.resize_token_embeddings(len(tokenizer))
model.eval()

# Step 4: Build a Trie and prefix_allowed_tokens_fn
answer_anchor = tokenizer.encode("<|answer|>", add_special_tokens=False)

class Trie:
    def __init__(self): self.root = {}
    def insert(self, tokens):
        node = self.root
        for t in tokens:
            node = node.setdefault(t, {})
    def get(self, prefix):
        node = self.root
        for t in prefix:
            if t in node:
                node = node[t]
            else:
                return []
        return list(node.keys())

trie = Trie()
valid_ids = set()
for text_id in set(asin2id.values()):
    token_ids = tokenizer.encode(text_id, add_special_tokens=False)
    if token_ids:
        trie.insert(token_ids)
        valid_ids.add(text_id)

def prefix_allowed_tokens_fn(batch_id, input_ids):
    input_ids = input_ids.tolist()
    try:
        answer_start = next(i for i in range(len(input_ids))
                            if input_ids[i:i+len(answer_anchor)] == answer_anchor)
        id_prefix = input_ids[answer_start + len(answer_anchor):]
    except StopIteration:
        return list(range(tokenizer.vocab_size))
    ids = trie.get(id_prefix)
    return ids if ids else [tokenizer.eos_token_id]

# Step 5: Inference with Trie constraints; keep the <|answer|> anchor.
# Generate in batches (beam=10, deduplicate per batch), accumulate top-50 candidates.
# ============================================================
import re, torch
from tqdm import tqdm

regex_word = re.compile(r"[A-Za-z0-9&+.\-]+")
canon = lambda s: re.sub(r"[-_.]", " ", s).lower().strip()

beams_per_iter = 10
topk_total     = 50
results = []

tokenizer.truncation_side = "left"
answer_anchor = tokenizer("<|answer|>", add_special_tokens=False)["input_ids"]
trie_prefix_fn = prefix_allowed_tokens_fn

for idx, row in tqdm(test_df.iterrows(), total=len(test_df)):
    prompt = (
        "Given the user's product history and reviews, recommend the next "
        "product (by item textual ID).\n\n"
        f"{row['history_prompt']}\n\n<|answer|>"
    )
    inputs = tokenizer(prompt,
                       return_tensors="pt",
                       truncation=True,
                       max_length=512).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    assert answer_anchor[0] in inputs["input_ids"][0], "anchor truncated"

    seen_first_tokens = set()
    cur_ids = []

    # Prefix function wrapper
    def ban_prefix(batch_id: int, input_ids):
        allowed = trie_prefix_fn(batch_id, input_ids)
        if input_ids.shape[-1] == prompt_len:
            allowed = [t for t in allowed if t not in seen_first_tokens]
        return allowed
    # -----------------------------------

    while len(cur_ids) < topk_total:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,
                num_beams=beams_per_iter,
                num_return_sequences=beams_per_iter,
                prefix_allowed_tokens_fn=ban_prefix,
                do_sample=False
            )

        prompt_ids = inputs["input_ids"][0]
        for g in outputs:
            new_ids = g[len(prompt_ids):]
            txt  = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            words = regex_word.findall(txt)
            if not words:
                continue
            pid = canon(" ".join(words))
            if pid in cur_ids:
                continue
            cur_ids.append(pid)                     # new ID
            seen_first_tokens.add(new_ids[0].item())
            if len(cur_ids) >= topk_total:
                break

    results.append(cur_ids[:topk_total])

    if idx == 0:
        print("Sample preds:", cur_ids[:15])

test_df["pred_list"] = results
test_df.to_csv(f"llama_prefix_{n_users}users{path}.csv", index=False)
print(f"[Stage 5] Inference complete ({topk_total} candidates per sample, beam={beams_per_iter})")


# In[ ]:


# ============================================================
# Stage 6: Evaluation Metrics (HR, NDCG, Hallucination Rate, Diversity)
# ============================================================
import re, pandas as pd, numpy as np

canon = lambda s: re.sub(r"[-_.]", " ", s).lower().strip()

# Step 1: Load results
df = pd.read_csv(f"llama_prefix_{n_users}users{path}.csv")
df['pred_list'] = df['pred_list'].apply(eval).apply(lambda lst: [canon(p) for p in lst])
df['target_text_id'] = df['target_text_id'].apply(canon)

with open(f"item_generative_id_{n_users}users{path}.txt", "r", encoding="utf-8") as f:
    valid_ids = {canon(line.strip().split(' ', 1)[1]) for line in f}

# Step 2: Define metrics
def hit_rate(pred_list, target, k):
    return int(target in pred_list[:k])

def ndcg(pred_list, target, k):
    if target in pred_list[:k]:
        idx = pred_list[:k].index(target)
        return 1 / np.log2(idx + 2)
    return 0

def hallucination_rate(pred_list, valid_ids, k):
    return np.mean([pred not in valid_ids for pred in pred_list[:k]])

def diversity(pred_list, k):
    return len(set(pred_list[:k])) / k

# Step 3: Evaluate at multiple K
metrics = {}
for k in [5, 10]:
    hr  = np.mean([hit_rate(p, t, k) for p, t in zip(df['pred_list'], df['target_text_id'])])
    nd  = np.mean([ndcg(p, t, k) for p, t in zip(df['pred_list'], df['target_text_id'])])
    hal = np.mean([hallucination_rate(p, valid_ids, k) for p in df['pred_list']])
    div = np.mean([diversity(p, k) for p in df['pred_list']])
    metrics[f"HR@{k}"]            = round(hr, 4)
    metrics[f"NDCG@{k}"]          = round(nd, 4)
    metrics[f"Hallucination@{k}"] = round(hal, 4)
    metrics[f"Diversity@{k}"]     = round(div, 4)

# Step 4: Print results
print("[Stage 6] Evaluation results:")
for k, v in metrics.items():
    print(f"{k}: {v}")


# In[ ]:


# Zero shot
# ============================================================
# Stage 4: Build prefix_allowed_tokens_fn (Trie-based)
# ============================================================
from transformers import AutoTokenizer
import torch

BASE_MODEL_PATH = "./llama_models/llama-3-8b-hf"

# Step 1: Load tokenizer and add a custom anchor token
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=False)
special_token = "<|answer|>"
tokenizer.add_special_tokens({'additional_special_tokens': [special_token]})
answer_anchor = tokenizer.encode(special_token, add_special_tokens=False)

# Step 2: Trie structure
class Trie:
    def __init__(self):
        self.root = {}
    def insert(self, tokens):
        node = self.root
        for t in tokens:
            node = node.setdefault(t, {})
    def get(self, prefix):
        node = self.root
        for t in prefix:
            if t in node:
                node = node[t]
            else:
                return []
        return list(node.keys())

# Step 3: Build valid textual ID token sequences
trie = Trie()
valid_ids = set()
with open(f"item_generative_id_{n_users}users{path}.txt", "r", encoding="utf-8") as f:
    for line in f:
        asin, text_id = line.strip().split(' ', 1)
        token_ids = tokenizer.encode(text_id, add_special_tokens=False)
        if token_ids:
            trie.insert(token_ids)
            valid_ids.add(text_id)

# Step 4: Define prefix_allowed_tokens_fn
def prefix_allowed_tokens_fn(batch_id, input_ids):
    input_ids = input_ids.tolist()
    try:
        answer_start = next(i for i in range(len(input_ids))
                            if input_ids[i:i+len(answer_anchor)] == answer_anchor)
        id_prefix = input_ids[answer_start + len(answer_anchor):]
    except StopIteration:
        return list(range(tokenizer.vocab_size))  # no anchor found, do not constrain
    ids = trie.get(id_prefix)
    return ids if ids else [tokenizer.eos_token_id]  # avoid infinite loops

print("[Stage 4] prefix_allowed_tokens_fn is ready for the generate step (<|answer|> anchor)")


# In[ ]:


# ============================================================
# Stage 5: Inference to Generate Recommendations (prefix-constrained)
# ============================================================
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# Step 1: Load data and mappings
df = pd.read_csv(f"gllm_input_{n_users}users{path}.csv")
with open(f"item_generative_id_{n_users}users{path}.txt", "r", encoding="utf-8") as f:
    asin2id = dict(line.strip().split(' ', 1) for line in f)

# Step 2: Build a leave-one-out test set
test_samples = []
for uid, group in df.groupby("user_id"):
    group = group.sort_values("timestamp")
    if len(group) < 2: continue
    history = group.iloc[:-1]
    target = group.iloc[-1]
    history_str = ""
    for _, row in history.iterrows():
        history_str += f"[Product]\nTitle: {row['title']}\nReview: {row['text']}\nDetails: {row['details']}\n\n"
    target_id = asin2id.get(str(target["parent_asin"]), "")
    if target_id:
        test_samples.append({
            "user_id": uid,
            "history_prompt": history_str.strip(),
            "target_text_id": target_id
        })

test_df = pd.DataFrame(test_samples)

# Step 3: Load the pretrained base model and tokenizer (add <|answer|>)
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)

BASE_MODEL_PATH = "./llama_models/llama-3-8b-hf"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=False)
tokenizer.add_special_tokens({'additional_special_tokens': ['<|answer|>']})

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto"
)

model.resize_token_embeddings(len(tokenizer))
model.eval()
print("[Stage 5] Model loaded: using the pretrained base only (no LoRA/adapter weights)")

# Step 4: Build a Trie and prefix_allowed_tokens_fn
answer_anchor = tokenizer.encode("<|answer|>", add_special_tokens=False)

class Trie:
    def __init__(self): self.root = {}
    def insert(self, tokens):
        node = self.root
        for t in tokens:
            node = node.setdefault(t, {})
    def get(self, prefix):
        node = self.root
        for t in prefix:
            if t in node:
                node = node[t]
            else:
                return []
        return list(node.keys())

trie = Trie()
valid_ids = set()
for text_id in set(asin2id.values()):
    token_ids = tokenizer.encode(text_id, add_special_tokens=False)
    if token_ids:
        trie.insert(token_ids)
        valid_ids.add(text_id)

def prefix_allowed_tokens_fn(batch_id, input_ids):
    input_ids = input_ids.tolist()
    try:
        answer_start = next(i for i in range(len(input_ids))
                            if input_ids[i:i+len(answer_anchor)] == answer_anchor)
        id_prefix = input_ids[answer_start + len(answer_anchor):]
    except StopIteration:
        return list(range(tokenizer.vocab_size))
    ids = trie.get(id_prefix)
    return ids if ids else [tokenizer.eos_token_id]

# Step 5: Inference with Trie constraints; keep the <|answer|> anchor.
# Generate in batches (beam=10, deduplicate per batch), accumulate top-50 candidates.
# ============================================================
import re, torch
from tqdm import tqdm

regex_word = re.compile(r"[A-Za-z0-9&+.\-]+")
canon = lambda s: re.sub(r"[-_.]", " ", s).lower().strip()

beams_per_iter = 10
topk_total     = 50
results = []

tokenizer.truncation_side = "left"
answer_anchor = tokenizer("<|answer|>", add_special_tokens=False)["input_ids"]
trie_prefix_fn = prefix_allowed_tokens_fn

for idx, row in tqdm(test_df.iterrows(), total=len(test_df)):
    prompt = (
        "Given the user's product history and reviews, recommend the next "
        "product (by item textual ID).\n\n"
        f"{row['history_prompt']}\n\n<|answer|>"
    )
    inputs = tokenizer(prompt,
                       return_tensors="pt",
                       truncation=True,
                       max_length=512).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    assert answer_anchor[0] in inputs["input_ids"][0], "anchor truncated"

    seen_first_tokens = set()
    cur_ids = []

    # Prefix function wrapper
    def ban_prefix(batch_id: int, input_ids):
        allowed = trie_prefix_fn(batch_id, input_ids)
        # Only filter when generating the very first token after the prompt
        if input_ids.shape[-1] == prompt_len:
            allowed = [t for t in allowed if t not in seen_first_tokens]
        return allowed
    # -----------------------------------

    while len(cur_ids) < topk_total:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,
                num_beams=beams_per_iter,
                num_return_sequences=beams_per_iter,
                prefix_allowed_tokens_fn=ban_prefix,
                do_sample=False
            )

        prompt_ids = inputs["input_ids"][0]
        for g in outputs:
            new_ids = g[len(prompt_ids):]
            txt  = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            words = regex_word.findall(txt)
            if not words:
                continue
            pid = canon(" ".join(words))
            if pid in cur_ids:
                continue
            cur_ids.append(pid)
            seen_first_tokens.add(new_ids[0].item())
            if len(cur_ids) >= topk_total:
                break

    results.append(cur_ids[:topk_total])

    if idx == 0:
        print("Sample preds:", cur_ids[:15])

test_df["pred_list"] = results
test_df.to_csv(f"llama_prefix_ICL_{n_users}users{path}.csv", index=False)
print(f"[Stage 5] Inference complete ({topk_total} candidates per sample, beam={beams_per_iter})")


# In[ ]:


# Evaluation
# ============================================================
# Stage 6: Evaluation Metrics (HR, NDCG, Hallucination Rate, Diversity)
# ============================================================
import re, pandas as pd, numpy as np

canon = lambda s: re.sub(r"[-_.]", " ", s).lower().strip()

# Step 1: Load results
df = pd.read_csv(f"llama_prefix_ICL_{n_users}users{path}.csv")
df['pred_list'] = df['pred_list'].apply(eval).apply(lambda lst: [canon(p) for p in lst])
df['target_text_id'] = df['target_text_id'].apply(canon)

with open(f"item_generative_id_{n_users}users{path}.txt", "r", encoding="utf-8") as f:
    valid_ids = {canon(line.strip().split(' ', 1)[1]) for line in f}

# Step 2: Define metrics
def hit_rate(pred_list, target, k):
    return int(target in pred_list[:k])

def ndcg(pred_list, target, k):
    if target in pred_list[:k]:
        idx = pred_list[:k].index(target)
        return 1 / np.log2(idx + 2)
    return 0

def hallucination_rate(pred_list, valid_ids, k):
    return np.mean([pred not in valid_ids for pred in pred_list[:k]])

def diversity(pred_list, k):
    return len(set(pred_list[:k])) / k

# Step 3: Evaluate at multiple K
metrics = {}
for k in [5, 10]:
    hr  = np.mean([hit_rate(p, t, k) for p, t in zip(df['pred_list'], df['target_text_id'])])
    nd  = np.mean([ndcg(p, t, k) for p, t in zip(df['pred_list'], df['target_text_id'])])
    hal = np.mean([hallucination_rate(p, valid_ids, k) for p in df['pred_list']])
    div = np.mean([diversity(p, k) for p in df['pred_list']])
    metrics[f"HR@{k}"]            = round(hr, 4)
    metrics[f"NDCG@{k}"]          = round(nd, 4)
    metrics[f"Hallucination@{k}"] = round(hal, 4)
    metrics[f"Diversity@{k}"]     = round(div, 4)

# Step 4: Print results
print("[Stage 6] Evaluation results:")
for k, v in metrics.items():
    print(f"{k}: {v}")


# In[ ]:


# Few-shot
# ============================================================
# Stage 4: Build prefix_allowed_tokens_fn (Trie-based)
# ============================================================
from transformers import AutoTokenizer

# Use the tokenizer from the pretrained base model
BASE_MODEL_PATH = "./llama_models/llama-3-8b-hf"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=False)
special_token = "<|answer|>"
tokenizer.add_special_tokens({'additional_special_tokens': [special_token]})
answer_anchor = tokenizer.encode(special_token, add_special_tokens=False)

# Trie data structure
class Trie:
    def __init__(self):
        self.root = {}
    def insert(self, tokens):
        node = self.root
        for t in tokens:
            node = node.setdefault(t, {})
    def get(self, prefix):
        node = self.root
        for t in prefix:
            if t in node:
                node = node[t]
            else:
                return []
        return list(node.keys())

# Build valid textual ID token sequences
trie = Trie()
valid_ids = set()
with open(f"item_generative_id_{n_users}users{path}.txt", "r", encoding="utf-8") as f:
    for line in f:
        asin, text_id = line.strip().split(' ', 1)
        token_ids = tokenizer.encode(text_id, add_special_tokens=False)
        if token_ids:
            trie.insert(token_ids)
            valid_ids.add(text_id)

# Define prefix_allowed_tokens_fn
def prefix_allowed_tokens_fn(batch_id, input_ids):
    input_ids = input_ids.tolist()
    try:
        answer_start = next(i for i in range(len(input_ids))
                            if input_ids[i:i+len(answer_anchor)] == answer_anchor)
        id_prefix = input_ids[answer_start + len(answer_anchor):]
    except StopIteration:
        return list(range(tokenizer.vocab_size))  # no anchor found, do not constrain
    ids = trie.get(id_prefix)
    return ids if ids else [tokenizer.eos_token_id]  # avoid infinite loops

print("[Stage 4] prefix_allowed_tokens_fn is ready for the generate step (<|answer|> anchor)")


# In[ ]:


# ============================================================
# Stage 5: Generate Recommendations (Few-shot ICL)
# ============================================================
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch, random, re, json

# Step 1: Load data and mappings
df = pd.read_csv(f"gllm_input_{n_users}users{path}.csv")
with open(f"item_generative_id_{n_users}users{path}.txt", "r", encoding="utf-8") as f:
    asin2id = dict(line.strip().split(' ', 1) for line in f)

# Step 2: Build a leave-one-out test set
test_samples = []
for uid, group in df.groupby("user_id"):
    group = group.sort_values("timestamp")
    if len(group) < 2: 
        continue
    history = group.iloc[:-1]
    target = group.iloc[-1]
    history_str = ""
    for _, row in history.iterrows():
        history_str += f"[Product]\nTitle: {row['title']}\nReview: {row['text']}\nDetails: {row['details']}\n\n"
    target_id = asin2id.get(str(target["parent_asin"]), "")
    if target_id:
        test_samples.append({
            "user_id": uid,
            "history_prompt": history_str.strip(),
            "target_text_id": target_id
        })
test_df = pd.DataFrame(test_samples)

# Step 3: Load the pretrained base model
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=False)
tokenizer.add_special_tokens({'additional_special_tokens': ['<|answer|>']})
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto"
)
model.resize_token_embeddings(len(tokenizer))
model.eval()
print("[Stage 5] Model loaded: using the pretrained base only (no LoRA/adapter weights)")

# Step 4: Build a Trie and prefix_allowed_tokens_fn
answer_anchor = tokenizer.encode("<|answer|>", add_special_tokens=False)

class Trie:
    def __init__(self): 
        self.root = {}
    def insert(self, tokens):
        node = self.root
        for t in tokens:
            node = node.setdefault(t, {})
    def get(self, prefix):
        node = self.root
        for t in prefix:
            if t in node:
                node = node[t]
            else:
                return []
        return list(node.keys())

trie = Trie()
valid_ids = set()
for text_id in set(asin2id.values()):
    token_ids = tokenizer.encode(text_id, add_special_tokens=False)
    if token_ids:
        trie.insert(token_ids)
        valid_ids.add(text_id)

def prefix_allowed_tokens_fn(batch_id, input_ids):
    input_ids = input_ids.tolist()
    try:
        answer_start = next(i for i in range(len(input_ids))
                            if input_ids[i:i+len(answer_anchor)] == answer_anchor)
        id_prefix = input_ids[answer_start + len(answer_anchor):]
    except StopIteration:
        return list(range(tokenizer.vocab_size))
    ids = trie.get(id_prefix)
    return ids if ids else [tokenizer.eos_token_id]

# Step 5: Build an exemplar bank (for few-shot ICL)
exemplar_bank = test_df.copy().reset_index(drop=True)
K_SHOTS = 2   # k = 0, 2, 4
random.seed(42)
print(f"[ICL] Exemplar bank size = {len(exemplar_bank)}, K={K_SHOTS}")

# Step 6: Define the ICL prompt builder
def build_icl_prompt(exemplar_rows, query_row):
    head = (
        "Given the user's product history and reviews, recommend the next "
        "product (by item textual ID).\n\n"
    )
    examples = ""
    for _, r in exemplar_rows.iterrows():
        examples += (
            "Example:\n"
            f"{r['history_prompt']}\n"
            f"Output (next item textual ID): {r['target_text_id']}\n\n"
        )
    query = (
        "Query:\n"
        f"{query_row['history_prompt']}\n\n"
        "<|answer|>"
    )
    return head + examples + query

# Step 7: Inference with Trie constraints and ICL prompts
regex_word = re.compile(r"[A-Za-z0-9&+.\-]+")
canon = lambda s: re.sub(r"[-_.]", " ", s).lower().strip()

beams_per_iter = 10
topk_total     = 50
results = []

tokenizer.truncation_side = "left"
answer_anchor = tokenizer("<|answer|>", add_special_tokens=False)["input_ids"]
trie_prefix_fn = prefix_allowed_tokens_fn

# Save the first K_SHOTS prompts for inspection
prompt_examples = []

for idx, row in tqdm(test_df.iterrows(), total=len(test_df)):
    if K_SHOTS > 0:
        # Few-shot ICL
        cand_idx = list(exemplar_bank.index)
        if idx in cand_idx:
            cand_idx.remove(idx)
        chosen = random.sample(cand_idx, k=min(K_SHOTS, len(cand_idx)))
        exemplars = exemplar_bank.loc[chosen]
        prompt = build_icl_prompt(exemplars, row)
    else:
        # Zero-shot
        prompt = (
            "Given the user's product history and reviews, recommend the next "
            "product (by item textual ID).\n\n"
            f"{row['history_prompt']}\n\n<|answer|>"
        )

    # Save the first K_SHOTS prompts
    if idx < K_SHOTS:
        prompt_examples.append({"user_id": row["user_id"], "prompt": prompt})

    # Generation
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    assert answer_anchor[0] in inputs["input_ids"][0], "anchor truncated"

    seen_first_tokens = set()
    cur_ids = []

    def ban_prefix(batch_id: int, input_ids):
        allowed = trie_prefix_fn(batch_id, input_ids)
        if input_ids.shape[-1] == prompt_len:
            allowed = [t for t in allowed if t not in seen_first_tokens]
        return allowed

    while len(cur_ids) < topk_total:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,
                num_beams=beams_per_iter,
                num_return_sequences=beams_per_iter,
                prefix_allowed_tokens_fn=ban_prefix,
                do_sample=False
            )
        prompt_ids = inputs["input_ids"][0]
        for g in outputs:
            new_ids = g[len(prompt_ids):]
            txt  = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            words = regex_word.findall(txt)
            if not words: 
                continue
            pid = canon(" ".join(words))
            if pid in cur_ids: 
                continue
            cur_ids.append(pid)
            seen_first_tokens.add(new_ids[0].item())
            if len(cur_ids) >= topk_total: 
                break

    results.append(cur_ids[:topk_total])

test_df["pred_list"] = results
test_df.to_csv(f"llama_prefix_{K_SHOTS}_{n_users}users{path}_ICL.csv", index=False)
print(f"[Stage 5] Inference complete ({topk_total} candidates per sample, beam={beams_per_iter}, K={K_SHOTS})")

# Save prompt examples
with open(f"icl_prompts_K{K_SHOTS}_{n_users}users{path}.json", "w", encoding="utf-8") as f:
    json.dump(prompt_examples, f, indent=2, ensure_ascii=False)
print(f"[ICL] Saved {len(prompt_examples)} prompt(s) to icl_prompts_K{K_SHOTS}_{n_users}users{path}.json")


# In[ ]:


# Evaluation
# ============================================================
# Stage 6: Evaluation Metrics (HR, NDCG, Hallucination Rate, Diversity)
# ============================================================
import re, pandas as pd, numpy as np

canon = lambda s: re.sub(r"[-_.]", " ", s).lower().strip()

# Step 1: Load results
df = pd.read_csv(f"llama_prefix_{K_SHOTS}_{n_users}users{path}_ICL.csv")
df['pred_list'] = df['pred_list'].apply(eval).apply(lambda lst: [canon(p) for p in lst])
df['target_text_id'] = df['target_text_id'].apply(canon)

with open(f"item_generative_id_{n_users}users{path}.txt", "r", encoding="utf-8") as f:
    valid_ids = {canon(line.strip().split(' ', 1)[1]) for line in f}

# Step 2: Define metrics
def hit_rate(pred_list, target, k):
    return int(target in pred_list[:k])

def ndcg(pred_list, target, k):
    if target in pred_list[:k]:
        idx = pred_list[:k].index(target)
        return 1 / np.log2(idx + 2)
    return 0

def hallucination_rate(pred_list, valid_ids, k):
    return np.mean([pred not in valid_ids for pred in pred_list[:k]])

def diversity(pred_list, k):
    return len(set(pred_list[:k])) / k

# Step 3: Evaluate at multiple K
metrics = {}
for k in [5, 10]:
    hr  = np.mean([hit_rate(p, t, k) for p, t in zip(df['pred_list'], df['target_text_id'])])
    nd  = np.mean([ndcg(p, t, k) for p, t in zip(df['pred_list'], df['target_text_id'])])
    hal = np.mean([hallucination_rate(p, valid_ids, k) for p in df['pred_list']])
    div = np.mean([diversity(p, k) for p in df['pred_list']])
    metrics[f"HR@{k}"]            = round(hr, 4)
    metrics[f"NDCG@{k}"]          = round(nd, 4)
    metrics[f"Hallucination@{k}"] = round(hal, 4)
    metrics[f"Diversity@{k}"]     = round(div, 4)

# Step 4: Print results
print("[Stage 6] Evaluation results:")
for k, v in metrics.items():
    print(f"{k}: {v}")


# In[ ]:


# Apply the same method to obtain results for the other two datasets(All_Beauty, Digital_Music).

