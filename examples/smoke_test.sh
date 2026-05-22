#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python scripts/generate_signals.py \
  --dataset trivia_qa \
  --split validation \
  --num_samples 2 \
  --model_name Llama-2-7b-chat \
  --num_generations 3 \
  --entailment_model deberta \
  --output outputs/smoke_signals.pkl \
  --csv_output outputs/smoke_signals_preview.csv

python scripts/build_training_data.py \
  --signals outputs/smoke_signals.pkl \
  --output outputs/smoke_train.pkl \
  --labeled_output outputs/smoke_labeled.pkl \
  --tokenizer_name meta-llama/Llama-2-7b-chat-hf \
  --policy semantic \
  --selection_policy quantile

python scripts/inspect_training_data.py outputs/smoke_train.pkl
