#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-outputs/smoke}"
REG="${2:-sigreg}"
SCHEDULE="${3:-constant}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_DISABLED=true
"$PYTHON" scripts/make_toy.py --output "$OUT/data"
"$PYTHON" RQ-VAE/main.py --device cpu --data_path "$OUT/data/Smoke/Smoke.emb.npy" \
  --ckpt_dir "$OUT/tokenizer" --num_emb_list 16 16 16 16 --e_dim 8 --layers 32 16 \
  --batch_size 32 --num_workers 0 --warmup_epochs 2 --epochs 3 --eval_step 1 \
  --regularizer "$REG" --reg_weight 0.01 --reg_schedule "$SCHEDULE" --num_projections 16 --threads 2
"$PYTHON" RQ-VAE/generate_indices.py --device cpu --checkpoint "$OUT/tokenizer/last_model.pth" \
  --data_path "$OUT/data/Smoke/Smoke.emb.npy" --output_dir "$OUT/data/Smoke" --dataset Smoke
"$PYTHON" TIGER/finetune.py --device cpu --base_model TIGER/ckpt/TIGER \
  --model_config configs/tiny_t5.json --data_path "$OUT/data" --dataset Smoke --index_file .index.json \
  --num_levels 4 --codebook_size 16 --output_dir "$OUT/recommender" \
  --epochs 1 --per_device_batch_size 16 --gradient_accumulation_steps 2 --logging_step 1
for SPLIT in validation test; do
  "$PYTHON" TIGER/test.py --device cpu --data_path "$OUT/data" --dataset Smoke --index_file .index.json \
    --num_levels 4 --codebook_size 16 --ckpt_path "$OUT/recommender" --split "$SPLIT" \
    --test_batch_size 8 --num_beams 10 --metrics hit@5,hit@10,ndcg@5,ndcg@10 \
    --results_file "$OUT/$SPLIT.json"
done
