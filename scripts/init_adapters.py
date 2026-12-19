"""Create one UNTRAINED LoRA adapter per task in adapters/<task>/, or only list the candidate layers.

    uv run python scripts/init_adapters.py --list     # print the layers and which ones would get LoRA
    uv run python scripts/init_adapters.py            # also create and save the adapters

An untrained adapter does not change the model's output, so it is a safe placeholder until
scripts/train_lora.py replaces it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from satquery import TASKS
from satquery.adapters import init_adapters, make_lora_config
from satquery.config import load_config
from satquery.vlm import VLM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", help="folder for the adapters, default adapters.dir from the config")
    parser.add_argument("--list", action="store_true", help="print the candidate layers and stop")
    parser.add_argument("--overwrite", action="store_true", help="replace adapters that already exist")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output = Path(args.output or cfg["adapters"]["dir"])
    existing = [task for task in TASKS if (output / task / "adapter_config.json").exists()]
    if existing and not (args.overwrite or args.list):
        parser.error(f"{output} already has adapters for {existing}; they may be trained. Use --overwrite to replace them.")

    vlm = VLM(cfg)
    if args.list:
        make_lora_config(vlm.model, cfg["adapters"])
        return
    model = init_adapters(vlm.model, cfg["adapters"], output)
    trainable, total = model.get_nb_trainable_parameters()
    base = total - len(TASKS) * trainable
    print(f"saved {len(TASKS)} untrained adapters to {output} ({trainable:,} parameters each, base model {base:,})")


if __name__ == "__main__":
    main()
