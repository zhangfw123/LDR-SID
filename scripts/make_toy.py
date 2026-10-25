"""Generate a small catalog using the repository's original data conventions."""
import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
args = parser.parse_args()
out = Path(args.output) / "Smoke"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
centers = rng.normal(size=(8, 24)) * 1.5
cluster = np.arange(96) % 8
x = (centers[cluster] + rng.normal(size=(96, 24)) * .3).astype("float32")
np.save(out / "Smoke.emb.npy", x)
(out / "Smoke.item_ids.json").write_text(json.dumps([str(i) for i in range(96)]))
interactions = {}
for u in range(24):
    pool = np.flatnonzero(cluster == u % 8)
    interactions[str(u)] = [str(i) for i in rng.choice(pool, 8, replace=False)]
(out / "Smoke.inter.json").write_text(json.dumps(interactions, indent=2) + "\n")
print(out)
