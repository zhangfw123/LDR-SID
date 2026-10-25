#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python RQ-VAE/generate_indices.py --checkpoint "${1:?last_model.pth}" \
  --data_path "${2:?catalog.npy}" --dataset "${3:?dataset name}" --output_dir "${4:?dataset directory}"
