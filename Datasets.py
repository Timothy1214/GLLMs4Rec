#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# Import libraries
import json
import os

import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter


# In[ ]:


# Load User Reviews
file_review = 'data/Appliances.jsonl'

# Load Metadata
file_meta = 'data/meta_Appliances.jsonl'


# In[ ]:


# === Step 1: Load and filter user interaction data ===
interaction_data = []
with open(file_review, "r") as f:
    for line in f:
        item = json.loads(line)
        if (
            'user_id' in item and 'parent_asin' in item and 'rating' in item and
            'timestamp' in item and 'title' in item and 'text' in item
        ):
            if item['asin'] == item['parent_asin']:  # Keep records where asin == parent_asin to avoid downstream mismatches
                interaction_data.append({
                    'user_id': item['user_id'],
                    'parent_asin': item['parent_asin'],
                    'rating': item['rating'],
                    'timestamp': item['timestamp'],
                    'verified_purchase': item.get('verified_purchase', ''),
                    'title': item['title'],
                    'text': item['text'],
                    'helpful_vote': item.get('helpful_vote', 0)
                })

df_inter = pd.DataFrame(interaction_data)
valid_users = df_inter['user_id'].value_counts()


# In[ ]:


# Keep users with at least 3 interactions
eligible_users = list(valid_users[valid_users >= 3].index)
df_inter = df_inter[df_inter['user_id'].isin(eligible_users)]


# In[ ]:


# === Step 2: Load and filter product metadata ===
meta_data = []
with open(file_meta, "r") as f:
    for line in f:
        item = json.loads(line)
        if 'parent_asin' in item and 'details' in item:
            meta_data.append({
                'parent_asin': item['parent_asin'],
                'average_rating': item.get('average_rating', ''),
                'rating_number': item.get('rating_number', ''),
                'images': item.get('images', []),
                'details': item['details']
            })

df_meta = pd.DataFrame(meta_data)

# Filter metadata to match parent_asin
valid_parent_asins = set(df_inter['parent_asin'].unique())
df_meta = df_meta[df_meta['parent_asin'].isin(valid_parent_asins)]


# In[ ]:


# === Step 3: Merge ===
df_full = pd.merge(df_inter, df_meta, on='parent_asin', how='inner')


# In[ ]:


# === Step 4: Save merged data to CSV ===
df_full.to_csv("gllm_input_Appliances.csv", index=False)
print(".csv saved. Total records:", len(df_full))


# In[ ]:


# Drop rows with missing fields
df = df_full.dropna(subset=['user_id', 'parent_asin', 'title', 'text', 'details', 'timestamp'])

# Ensure timestamp is sortable
df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
df = df.dropna(subset=['timestamp'])


# In[ ]:


# Function to construct samples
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
            
            sample = {
                "instruction": "Given the user's product history and reviews, recommend the next item they might like.",
                "context": context_text.strip(),
                "target": target_item["parent_asin"]
            }
            samples.append(sample)
    return samples


# In[ ]:


# Construct and save to JSONL
samples = construct_samples(df, context_len=2)
with open("gllm_samples_Appliances.jsonl", "w", encoding="utf-8") as f:
    for s in samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

print(f"Generated {len(samples)} samples and saved to .jsonl.")


# In[ ]:


# Apply the same method to obtain gllm_samples_Beauty.jsonl, gllm_samples_DM.jsonl(Digital music).

