#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Pass the catalog embeddings, checkpoint directory, and regularizer explicitly.
python RQ-VAE/main.py --data_path "${1:?catalog.npy}" --ckpt_dir "${2:?output directory}" \
  --regularizer "${3:-sigreg}" --warmup_epochs 200 --epochs 2000 --device auto
