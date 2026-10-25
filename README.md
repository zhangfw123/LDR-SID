# LDR-SID

Code for **Rethinking Semantic ID Construction: Latent Distribution Regularization for Generative Recommendation**.

## Setup

Run from this directory with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Prepare `data/Example/Example.emb.npy` (fixed N × D embeddings),
`Example.item_ids.json` (item IDs in embedding-row order), and
`Example.inter.json` (user ID → chronological item-ID list).

```bash
# Train the tokenizer: warm-up, codebook initialization, and joint training.
python scripts/train_tokenizer.py --config configs/sigreg.json \
  --data_path data/Example/Example.emb.npy --item_ids data/Example/Example.item_ids.json \
  --ckpt_dir outputs/example/tokenizer --device cuda:0

# Generate collision-free SIDs.
python RQ-VAE/generate_indices.py \
  --checkpoint outputs/example/tokenizer/last_model.pth \
  --data_path data/Example/Example.emb.npy --item_ids data/Example/Example.item_ids.json \
  --dataset Example --output_dir data/Example --device cuda:0

# Train the recommender.
python TIGER/finetune.py --device cuda --data_path data --dataset Example \
  --output_dir outputs/example/recommender

# Evaluate.
python TIGER/test.py --device cuda --data_path data --dataset Example \
  --ckpt_path outputs/example/recommender --split test --num_beams 20 \
  --results_file outputs/example/test.json
```

Use `configs/visreg.json`, `configs/baseline.json`, or `configs/sigreg_decay.json`
for the other variants. Use `--device cpu` to run without CUDA.

```bash
# Small synthetic end-to-end run.
bash scripts/smoke.sh
```
