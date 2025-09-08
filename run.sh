#!/usr/bin/env bash
set -euo pipefail

# create env
conda create -n gllms4rec python=3.10 -y || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gllms4rec
pip install -r requirements.txt

# data -> baselines -> generative pipeline
python Datasets.py
python "Baseline Recommender.py"
python GLLMs4Rec.py
