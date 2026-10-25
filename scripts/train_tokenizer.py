"""Translate a JSON configuration into the upstream RQ-VAE/main.py CLI."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def config_to_cli(config):
    arguments = []
    for key, value in config.items():
        if isinstance(value, bool):
            arguments.append(("--" if value else "--no-") + key)
        else:
            arguments.append("--" + key)
            if isinstance(value, list):
                arguments.extend(str(v) for v in value)
            else:
                arguments.append(str(value))
    return arguments


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--item_ids")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    config.update(data_path=args.data_path, ckpt_dir=args.ckpt_dir, device=args.device)
    if args.item_ids:
        config["item_ids"] = args.item_ids
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / "RQ-VAE/main.py")]
    subprocess.run(command + config_to_cli(config), check=True)


if __name__ == "__main__":
    main()
