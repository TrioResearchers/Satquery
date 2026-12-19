"""Compare the backbones on the same grounding samples: parse rate and IoU at 0.5.

    uv run python scripts/compare_backbones.py --samples val.jsonl --limit 200 --output compare.json

Each line of the JSONL file: {"image": "a.png", "expression": "the red ship", "box": [x0, y0, x1, y1]}.
`box` is in pixels of the image (or 0-1000 with --box-scale 1000). Image paths are relative to the
JSONL file. Base models only, no adapters, greedy decoding. Nothing is downloaded but the weights.

The score uses the FIRST box the model returns, because each expression names one object.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from satquery.config import load_config
from satquery.io import read_plain_image
from satquery.tasks import box_iou, build_prompt, parse


class Asker(Protocol):
    def ask(self, images: list[Image.Image], prompt: str) -> str: ...


def read_samples(path: Path, limit: int | None) -> list[dict[str, Any]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples = [json.loads(line) for line in lines[:limit]]
    for number, sample in enumerate(samples, start=1):
        if missing := {"image", "expression", "box"} - sample.keys():
            raise ValueError(f"sample {number} has no {sorted(missing)}")
        x0, y0, x1, y1 = sample["box"]
        if not (x0 < x1 and y0 < y1):
            raise ValueError(f"sample {number}: box must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1")
    if not samples:
        raise ValueError(f"{path} has no samples")
    return samples


def run_backbone(vlm: Asker, samples: list[dict[str, Any]], root: Path, box_scale: str) -> list[dict[str, Any]]:
    """One record per sample, with the raw text, so that failures can be read later."""
    records = []
    for sample in samples:
        scene = read_plain_image(root / sample["image"])
        with Image.open(root / sample["image"]) as image:
            raw = vlm.ask(
                [image.convert("RGB")], build_prompt("grounding", sample["expression"], ["satellite image in true colour."])
            )
        truth = [float(v) for v in sample["box"]]
        if box_scale == "1000":
            truth = [v / 1000 * size for v, size in zip(truth, (scene.width, scene.height) * 2)]
        result = parse("grounding", raw, scene)
        boxes = [o.box_px for o in result.objects if o.kind == "box"]
        records.append(
            {**sample, "raw": raw, "parse_method": result.parse_method, "iou": box_iou(boxes[0], truth) if boxes else 0.0}
        )
    return records


def summarise(records: list[dict[str, Any]]) -> dict[str, float]:
    n = len(records)
    return {
        "samples": n,
        "parse_rate": sum(r["parse_method"] != "none" for r in records) / n,
        "valid_json_rate": sum(r["parse_method"] == "json" for r in records) / n,
        "accuracy_at_iou_0.5": sum(r["iou"] >= 0.5 for r in records) / n,
        "mean_iou": sum(r["iou"] for r in records) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="use only the first N samples")
    parser.add_argument("--box-scale", choices=("px", "1000"), default="px")
    parser.add_argument("--backbones", nargs="+", help="keys of `backbones` in the config, default all")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", type=Path, help="write all raw outputs and scores to this JSON file")
    args = parser.parse_args()

    import torch

    from satquery.vlm import VLM

    cfg = load_config(args.config)
    samples = read_samples(args.samples, args.limit)
    summary, records = {}, {}
    for name in args.backbones or list(cfg["backbones"]):
        vlm = VLM(cfg, name)
        records[name] = run_backbone(vlm, samples, args.samples.parent, args.box_scale)
        summary[name] = summarise(records[name])
        del vlm  # free the GPU before the next backbone
        gc.collect()
        torch.cuda.empty_cache()

    metrics = list(next(iter(summary.values())))
    print(f"{'backbone':16}" + "".join(f"{m:>22}" for m in metrics))
    for name, values in summary.items():
        print(f"{name:16}" + "".join(f"{values[m]:>22.3f}" if m != "samples" else f"{values[m]:>22}" for m in metrics))
    if args.output:
        args.output.write_text(json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
