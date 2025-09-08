#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
import os
from recbole.quick_start import run_recbole
from IPython.display import display
from itertools import product


# In[ ]:


import torch
print("CUDA available:", torch.cuda.is_available())
print("CUDA device name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")


# In[ ]:


path = '_Appliances'


# In[ ]:


# Load original file
df = pd.read_csv(f"gllm_input{path}.csv")
df = df[['user_id', 'parent_asin', 'rating', 'timestamp']]
df = df.rename(columns={'parent_asin': 'item_id'})
df = df.sort_values(by=['user_id', 'timestamp'])

# Create folders
os.makedirs(f"dataset/gllm4rec_full{path}", exist_ok=True)

# Save
full_path = f"dataset/gllm4rec_full{path}/gllm4rec_full{path}.inter"
df.to_csv(full_path, sep='\t', index=False)


# In[ ]:


# Create .dataset config
dataset_config = """field_separator: '\\t'
USER_ID_FIELD: user_id
ITEM_ID_FIELD: item_id
RATING_FIELD: rating
TIME_FIELD: timestamp
load_col:
  inter: [user_id, item_id, rating, timestamp]
"""

with open(f"dataset/gllm4rec_full{path}/gllm4rec_full{path}.dataset", "w") as f:
    f.write(dataset_config)


# In[ ]:


# Save results
# Initialize results DataFrame
baseline_results = pd.DataFrame(columns=['Model', 'HR@5', 'NDCG@5', 'HR@10', 'NDCG@10'])

# Helper to append results
def add_result(model_name, test_result_dict):
    print(f"{model_name} Test Results:")
    for metric, value in test_result_dict.items():
        print(f"{metric}: {value:.4f}")
    
    # Append to the global baseline_results
    row = {
        'Model': model_name,
        'HR@5': test_result_dict.get('hit@5', 0.0),
        'NDCG@5': test_result_dict.get('ndcg@5', 0.0),
        'HR@10': test_result_dict.get('hit@10', 0.0),
        'NDCG@10': test_result_dict.get('ndcg@10', 0.0)
    }
    global baseline_results
    baseline_results = pd.concat([baseline_results, pd.DataFrame([row])], ignore_index=True)


# In[ ]:


ItemKNN_config = {
    'data_path': './dataset',
    'use_gpu': True,  
    'epochs': 50,
    'train_batch_size': 512,
    'eval_step': 5,
    'metrics': ['Hit', 'NDCG'],
    'topk': [5, 10],
    'valid_metric': 'Hit@10',
    'eval_args': {
        'split': {'LS': 'valid_and_test'},
        'order': 'TO',
        'mode': 'full'
    },
    'train_neg_sample_args': None,
    'field_separator': '\t',
    'encoding': 'utf-8',
    'load_col': {
        'inter': ['user_id', 'item_id', 'rating', 'timestamp']
    },
    'unify_data_type': False,
    'show_progress': False,
    'state': 'INFO',
    'log_wandb': False,
    'save_dataset': False,
    'save_dataloaders': False
}


# In[ ]:


result = run_recbole(
    model='ItemKNN',
    dataset=f'gllm4rec_full{path}',
    config_dict=ItemKNN_config,
    saved=False,
)
print(result)
add_result('ItemKNN', result['test_result'])


# In[ ]:


gru_config = {
    'data_path': './dataset',
    'use_gpu': True,
    'epochs': 50,
    'train_batch_size': 512,
    'eval_step': 5,
    'metrics': ['Hit', 'NDCG'],
    'topk': [5, 10],
    'valid_metric': 'Hit@10',
    'eval_args': {
        'split': {'LS': 'valid_and_test'},
        'order': 'TO',
        'mode': 'full'
    },
    'field_separator': '\t',
    'encoding': 'utf-8',
    'load_col': {
        'inter': ['user_id', 'item_id', 'rating', 'timestamp']
    },
    'unify_data_type': False,
    'show_progress': False,
    'state': 'INFO',
    'log_wandb': False,
    'save_dataset': False,
    'save_dataloaders': False,
    'train_neg_sample_args': None  
}


# In[ ]:


result = run_recbole(
    model='GRU4Rec',
    dataset=f'gllm4rec_full{path}',
    config_dict=gru_config,
    saved=False
)
add_result('GRU4Rec', result['test_result'])


# In[ ]:


bert_config = {
    'data_path': './dataset',
    'use_gpu': True,
    'epochs': 50,
    'train_batch_size': 512,
    'eval_step': 5,
    'metrics': ['Hit', 'NDCG'],
    'topk': [5, 10],
    'valid_metric': 'Hit@10',
    'eval_args': {
        'split': {'LS': 'valid_and_test'},
        'order': 'TO',
        'mode': 'full'
    },
    'field_separator': '\t',
    'encoding': 'utf-8',
    'load_col': {
        'inter': ['user_id', 'item_id', 'rating', 'timestamp']
    },
    'unify_data_type': False,
    'show_progress': False,
    'state': 'INFO',
    'log_wandb': False,
    'save_dataset': False,
    'save_dataloaders': False,
    'train_neg_sample_args': None,  
}


# In[ ]:


result = run_recbole(
    model='BERT4Rec',
    dataset=f'gllm4rec_full{path}',
    config_dict=bert_config,
    saved=False
)
add_result('BERT4Rec', result['test_result'])


# In[ ]:


# Step 1: Prepare the hyperparameter configuration list
param_grid = [
    {'learning_rate': 0.0020, 'train_batch_size': 256, 'dropout_prob': 0.2, 'bert_num_layers': 3, 'bert_hidden_size': 256},
    {'learning_rate': 0.0015, 'train_batch_size': 256, 'dropout_prob': 0.1, 'bert_num_layers': 3, 'bert_hidden_size': 256},
    {'learning_rate': 0.001,  'train_batch_size': 256, 'dropout_prob': 0.2, 'bert_num_layers': 3, 'bert_hidden_size': 128},
]


# In[ ]:


# Step 2: Define the base configuration (bert_base_config)
bert_base_config = {
    'data_path': './dataset',
    'use_gpu': True,
    'epochs': 50,
    'eval_step': 5,
    'metrics': ['Hit', 'NDCG'],
    'topk': [5, 10],
    'valid_metric': 'Hit@10',
    'eval_args': {
        'split': {'LS': 'valid_and_test'},
        'order': 'TO',
        'mode': 'full'
    },
    'field_separator': '\t',
    'encoding': 'utf-8',
    'load_col': {
        'inter': ['user_id', 'item_id', 'rating', 'timestamp']
    },
    'unify_data_type': False,
    'show_progress': False,
    'state': 'INFO',
    'log_wandb': False,
    'save_dataset': False,
    'save_dataloaders': False,
    'train_neg_sample_args': None, 
}


# In[ ]:


# Step 3: Iterate over configs, train, and log results
tuned_results = []

for i, params in enumerate(param_grid):
    print(f"\nTesting Param Set {i+1}: {params}")
    config = {**bert_base_config, **params}
    result = run_recbole(
        model='BERT4Rec',
        dataset=f'gllm4rec_full{path}',
        config_dict=config,
        saved=False
    )
    test_result = result['test_result']
    row = {
        'Set': i+1,
        'learning_rate': params['learning_rate'],
        'batch_size': params['train_batch_size'],
        'dropout': params['dropout_prob'],
        'layers': params['bert_num_layers'],
        'hidden': params['bert_hidden_size'],
        'HR@5': test_result.get('hit@5', 0.0),
        'NDCG@5': test_result.get('ndcg@5', 0.0),
        'HR@10': test_result.get('hit@10', 0.0),
        'NDCG@10': test_result.get('ndcg@10', 0.0)
    }
    tuned_results.append(row)

# Convert to a table for inspection
df_tuned = pd.DataFrame(tuned_results)
df_tuned


# In[ ]:


# Apply the best hyperparameters (Set 1)
bert_best_params = {
    'learning_rate': 0.001,
    'train_batch_size': 256,
    'dropout_prob': 0.2,
    'bert_num_layers': 3,
    'bert_hidden_size': 128
}

bert_config_tuned = {**bert_config, **bert_best_params}

result = run_recbole(
    model='BERT4Rec',
    dataset=f'gllm4rec_full{path}',
    config_dict=bert_config_tuned,
    saved=False
)


# In[ ]:


print("Baseline Evaluation Results:")
display(baseline_results)


# In[ ]:


# Apply the same method to obtain results for the other two datasets(All_Beauty, Digital_Music), adjusting specific parameters for each dataset as needed.

