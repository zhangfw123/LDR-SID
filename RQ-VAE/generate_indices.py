import collections
import json
import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from datasets import EmbDataset
from models.rqvae import RQVAE
from sid_utils import raw_code_metrics, repair_collisions

def check_collision(all_indices_str):
    tot_item = len(all_indices_str)
    tot_indice = len(set(all_indices_str.tolist()))
    return tot_item==tot_indice

def get_indices_count(all_indices_str):
    indices_count = collections.defaultdict(int)
    for index in all_indices_str:
        indices_count[index] += 1
    return indices_count

def get_collision_item(all_indices_str):
    index2id = {}
    for i, index in enumerate(all_indices_str):
        if index not in index2id:
            index2id[index] = []
        index2id[index].append(i)

    collision_item_groups = []

    for index in index2id:
        if len(index2id[index]) > 1:
            collision_item_groups.append(index2id[index])

    return collision_item_groups

def parse_args():
    parser = argparse.ArgumentParser(description="Generate and repair RQ-VAE semantic IDs")
    parser.add_argument("--checkpoint", required=True, help="Trained last_model.pth")
    parser.add_argument("--data_path", required=True, help="The fixed catalog embeddings")
    parser.add_argument("--item_ids", help="Ordered item IDs JSON for an NPY input")
    parser.add_argument("--dataset", default="Catalog")
    parser.add_argument("--output_dir", required=True, help="Produces DATASET.index.json here")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def generate_indices(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("batch_size and threads must be positive")
    torch.set_num_threads(args.threads)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt.get("stage") != "joint":
        raise ValueError("SID generation requires a joint-stage checkpoint")
    data = EmbDataset(args.data_path, getattr(args, "item_ids", None))
    if data.catalog_sha256 != ckpt["catalog_sha256"]:
        raise ValueError("Catalog embeddings or item order differ from tokenizer training")
    model = RQVAE(**ckpt["model_args"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    if not all(quantizer.initted for quantizer in model.rq.vq_layers):
        raise ValueError("SID generation requires initialized codebooks in the joint-stage checkpoint")
    model = model.to(device)
    model.eval()
    data_loader = DataLoader(data, num_workers=args.num_workers, batch_size=args.batch_size,
                             shuffle=False, pin_memory=device.type == "cuda")
    all_indices, all_latents, all_residuals = [], [], []
    reconstruction_sse = 0.
    with torch.no_grad():
        for embeddings, emb_idx in tqdm(data_loader, desc="SID generation"):
            embeddings = embeddings.to(device)
            latent = model.encoder(embeddings)
            indices = model.get_indices(embeddings, use_sk=False)
            indices = indices.view(-1, indices.shape[-1])
            residual = latent.clone()
            quantized = torch.zeros_like(latent)
            final_residual = latent
            for level, quantizer in enumerate(model.rq.vq_layers):
                if level == len(model.rq.vq_layers) - 1:
                    final_residual = residual.clone()
                selected = quantizer.embedding(indices[:, level])
                residual = residual - selected
                quantized = quantized + selected
            difference = (model.decoder(quantized) - embeddings).cpu().double()
            reconstruction_sse += difference.square().sum().item()
            all_indices.append(indices.cpu().numpy())
            all_latents.append(latent.cpu().numpy())
            all_residuals.append(final_residual.cpu().numpy())

    raw_codes = np.concatenate(all_indices)
    latents = np.concatenate(all_latents)
    final_residuals = np.concatenate(all_residuals)
    sizes = [layer.n_e for layer in model.rq.vq_layers]
    if len(set(sizes)) != 1:
        raise ValueError("The manuscript configuration requires equal codebook sizes")
    books = model.rq.get_codebook().detach().cpu().numpy()
    raw_metrics = raw_code_metrics(raw_codes, sizes[0])
    raw_metrics["reconstruction_mse"] = reconstruction_sse / data.embeddings.size
    quantized = books[np.arange(len(books))[None, :], raw_codes].sum(1)
    raw_metrics["latent_quantization_mse"] = float(np.square(latents.astype(np.float64) - quantized).mean())
    repaired_codes, repair_stats = repair_collisions(raw_codes, final_residuals, books[-1])

    # Preserve the upstream item -> [<a_i>, <b_j>, ...] JSON interface.
    if len(books) > 26:
        raise ValueError("At most 26 lettered codebook namespaces are supported")
    prefix = ["<" + chr(ord("a") + level) + "_{}>" for level in range(len(books))]
    def mapping(codes):
        return {item: [prefix[level].format(int(code)) for level, code in enumerate(row)]
                for item, row in zip(data.item_ids, codes)}

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = [f"{args.dataset}.index.json", f"{args.dataset}.raw.index.json", f"{args.dataset}.sid_metrics.json",
             "raw_codes.npy", "codes.npy", "latents.npy", "final_residuals.npy"]
    if any((output_dir / name).exists() for name in names):
        raise FileExistsError("SID outputs already exist; choose a new output directory")
    metrics = {"raw": raw_metrics, "repair": repair_stats, "catalog_sha256": data.catalog_sha256}
    for filename, value in [(names[0], mapping(repaired_codes)), (names[1], mapping(raw_codes)), (names[2], metrics)]:
        (output_dir / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    for name, values in [("raw_codes.npy", raw_codes), ("codes.npy", repaired_codes),
                         ("latents.npy", latents), ("final_residuals.npy", final_residuals)]:
        np.save(output_dir / name, values)
    print(json.dumps(metrics["repair"], indent=2))
    return metrics


if __name__ == "__main__":
    generate_indices(parse_args())
