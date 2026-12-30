"""Build training data for `change_vqa` from LEVIR-CD: photo pairs with a mask of the buildings that changed.

    python scripts/prepare_change_data.py --output /kaggle/working/data

LEVIR-CD has 637 pairs of 1024-pixel aerial photos (0.5 m per pixel) and is for ACADEMIC USE ONLY:
https://justchenhao.github.io/LEVIR/. The script reads a copy on Hugging Face (about 2.5 GB) that keeps the
authors' division into 445 training, 64 validation and 128 test pairs, and writes train.jsonl, val.jsonl and
test.jsonl with the same division.

Each pair is cut into four 512-pixel tiles, and each changed building in the mask becomes one box. Buildings that
touch in the mask share a box. Pieces narrower than --min-side pixels are ignored: specks, and buildings cut off by
the edge of the tile. A tile is left out if it has only such pieces, or more than --max-regions boxes, because the
answer gets very long.

There are three kinds of rows, named in the extra key "kind" (train_lora.py ignores it):
- normal: the photos in their real order. Buildings were built.
- swapped: the same tile with the two photos exchanged. Buildings were removed. LEVIR-CD shows almost only new
  buildings, so without these rows the model may never learn removal.
- no_change: a tile without any changed building, a third of the rows if there are enough. Half of them have the
  photos exchanged as well, so that the order of the photos says nothing about whether there is a change.

The masks mark buildings only. Other things, such as trees, roads and cars, can differ in a "No change." tile, and a
building that was replaced by another one counts as new. In a few pairs a building really was removed; the masks do not
say so, and the row has it the wrong way round.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rasterio.features import shapes

from satquery.config import load_config
from satquery.data import read_training_rows
from satquery.render import LEGENDS
from satquery.tasks import build_prompt

LEVIR = ("EVER-Z/torchange_levircd", "0e2b4b4f7fd844f33ae7924ce81f3da4ae6d2e3e")  # a copy of the authors' files
FILES = {
    "train": [f"data/train-0000{i}-of-00004.parquet" for i in range(4)],
    "val": ["data/val-00000-of-00001.parquet"],
    "test": ["data/test-00000-of-00001.parquet"],
}
KINDS = ("normal", "swapped", "no_change")
VIEWS = [f"before image: {LEGENDS['rgb']}.", f"after image: {LEGENDS['rgb']}."]

# Question -> what it asks for. The answer depends on it, see answer_to. Apart from the general "What changed?", the
# questions name buildings, because "No change." would be wrong where a road was built.
QUESTIONS = {
    "What changed?": "what",
    "What happened to the buildings?": "what",
    "How did the buildings change?": "what",
    "Did any buildings change?": "any",
    "Is there any change in the buildings?": "any",
    "Were any buildings built?": "built",
    "Are there new buildings in the after image?": "built",
    "Were any buildings removed?": "removed",
    "Did any buildings disappear?": "removed",
    "Where did buildings change?": "where",
    "In which part of the image did buildings change?": "where",
}

Box = tuple[int, int, int, int]


@dataclass
class Tile:
    name: str  # start of the file names of its two photos
    boxes: list[Box]  # changed buildings on the 0-1000 scale; [] = no change


def find_boxes(mask: np.ndarray, min_side: int) -> tuple[list[Box], int]:
    """Boxes of the changed areas on the 0-1000 scale, from top to bottom, and the number of ignored pieces."""
    height, width = mask.shape
    filled = (mask > 0).astype("uint8")
    boxes, ignored = [], 0
    for shape, _ in shapes(filled, mask=filled > 0, connectivity=8):
        xs, ys = zip(*shape["coordinates"][0])
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        if min(x1 - x0, y1 - y0) < min_side:
            ignored += 1
            continue
        boxes.append(tuple(round(v) for v in (x0 * 1000 / width, y0 * 1000 / height, x1 * 1000 / width, y1 * 1000 / height)))
    return sorted(boxes, key=lambda b: (b[1], b[0])), ignored


def place_of(boxes: Sequence[Box]) -> str:
    """Words for the part of the picture that holds the centres of all boxes."""
    xs, ys = [(b[0] + b[2]) / 2 for b in boxes], [(b[1] + b[3]) / 2 for b in boxes]
    vertical = "top" if max(ys) < 500 else "bottom" if min(ys) >= 500 else ""
    horizontal = "left" if max(xs) < 500 else "right" if min(xs) >= 500 else ""
    if vertical and horizontal:
        return f"in the {vertical} {horizontal}"
    if vertical:
        return f"in the {vertical} half"
    return f"in the {horizontal} half" if horizontal else "in several parts of the image"


def answer_to(asks: str, kind: str, boxes: Sequence[Box]) -> str:
    if kind == "no_change":
        return "No change." if asks in ("what", "where") else "No."
    verb = "built" if kind == "normal" else "removed"
    if len(boxes) == 1:
        fact = "a new building was built" if verb == "built" else "a building was removed"
    else:
        fact = "new buildings were built" if verb == "built" else "buildings were removed"
    if asks == "where":
        fact += f" {place_of(boxes)}"
    if asks in ("what", "where"):
        return f"{fact[0].upper()}{fact[1:]}."
    return f"{'Yes' if asks in ('any', verb) else 'No'}, {fact}."


def make_row(tile: Tile, kind: str, rng: random.Random) -> dict[str, Any]:
    question, asks = rng.choice(list(QUESTIONS.items()))
    names = [f"images/{tile.name}_before.jpg", f"images/{tile.name}_after.jpg"]
    if kind == "swapped" or (kind == "no_change" and rng.random() < 0.5):
        names.reverse()
    return {
        "images": names,
        "task": "change_vqa",
        "kind": kind,
        "prompt": build_prompt("change_vqa", question, VIEWS),
        "target": {
            "changed": kind != "no_change",
            "answer": answer_to(asks, kind, tile.boxes),
            "regions": [list(b) for b in tile.boxes],
        },
    }


def rows_of_tiles(tiles: Sequence[Tile], limit: int | None, rng: random.Random) -> list[dict[str, Any]]:
    """Two rows per changed tile, and half as many rows without a change (fewer if there are not enough tiles)."""
    changed = [t for t in tiles if t.boxes]
    unchanged = [t for t in tiles if not t.boxes]
    rng.shuffle(changed)
    rng.shuffle(unchanged)
    if limit is not None:
        changed = changed[: max(1, limit // 3)]
    rows = [make_row(tile, kind, rng) for tile in changed for kind in ("normal", "swapped")]
    rows += [make_row(tile, "no_change", rng) for tile in unchanged[: len(changed)]]
    rng.shuffle(rows)
    return rows


def cut_pair(
    name: str, before: Image.Image, after: Image.Image, mask: Image.Image, size: int, min_side: int, max_regions: int
) -> Iterator[tuple[str, Tile | None, tuple[Image.Image, Image.Image] | None]]:
    """(result, tile, its two photos) per tile. Result is "changed", "no change" or why the tile is left out."""
    if not before.size == after.size == mask.size:
        raise ValueError(f"{name}: the photos and the mask have different sizes")
    marked = np.array(mask.convert("L"))
    corners = [(x, y) for y in range(0, mask.height - size + 1, size) for x in range(0, mask.width - size + 1, size)]
    for number, (x, y) in enumerate(corners):
        boxes, ignored = find_boxes(marked[y : y + size, x : x + size], min_side)
        if len(boxes) > max_regions:
            yield "too many buildings", None, None
        elif ignored and not boxes:
            yield "only specks", None, None
        else:
            window = (x, y, x + size, y + size)
            photos = (before.crop(window).convert("RGB"), after.crop(window).convert("RGB"))
            yield "changed" if boxes else "no change", Tile(f"levir_{name}_{number}", boxes), photos


def read_pairs(split: str) -> Iterator[tuple[str, Image.Image, Image.Image, Image.Image]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for file in FILES[split]:
        path = hf_hub_download(LEVIR[0], file, repo_type="dataset", revision=LEVIR[1])
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
            for pair in batch.to_pylist():
                name = Path(pair["image_name"]).stem
                if name.split("_")[0] != split:
                    raise ValueError(f"{file} holds {name}, which is not a {split} pair")
                yield name, *(Image.open(io.BytesIO(pair[k]["bytes"])) for k in ("t1_image", "t2_image", "change_mask"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=Path, help="new folder for the JSONL files and images/")
    parser.add_argument("--splits", nargs="+", default=list(FILES), choices=list(FILES), help="default: all three")
    parser.add_argument("--limit", type=int, help="about this many rows per split, a third of each kind (default: all)")
    parser.add_argument("--max-regions", type=int, default=15, help="leave out tiles with more boxes (default 15)")
    parser.add_argument("--min-side", type=int, default=10, help="ignore pieces narrower than this, in pixels (default 10)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="config.yaml", help="for tiling.chip_size, the size of the tiles")
    args = parser.parse_args()
    if any((args.output / f"{split}.jsonl").exists() for split in FILES):
        parser.error(f"{args.output} already holds training data; choose another folder or delete it")

    size = load_config(args.config)["tiling"]["chip_size"]
    images = args.output / "images"
    images.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        print(f"{split}: reading LEVIR-CD ...", flush=True)
        tiles, found = [], Counter()
        for name, before, after, mask in read_pairs(split):
            for result, tile, photos in cut_pair(name, before, after, mask, size, args.min_side, args.max_regions):
                found[result] += 1
                if tile and photos:
                    tiles.append(tile)
                    for photo, when in zip(photos, ("before", "after")):
                        photo.save(images / f"{tile.name}_{when}.jpg", quality=95, subsampling=0)
        rows = rows_of_tiles(tiles, args.limit, random.Random(f"{args.seed} {split}"))
        used = {Path(path).name for row in rows for path in row["images"]}
        for tile in tiles:  # photos that no row shows
            for when in ("before", "after"):
                if f"{tile.name}_{when}.jpg" not in used:
                    (images / f"{tile.name}_{when}.jpg").unlink()
        path = args.output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        kinds = Counter(row["kind"] for row in rows)
        print(f"{split}: tiles: {', '.join(f'{n} {result}' for result, n in found.most_common())}")
        # read_training_rows makes the same check as train_lora.py
        print(f"{path}: {len(read_training_rows(path, 'change_vqa'))} rows: {', '.join(f'{kinds[k]} {k}' for k in KINDS)}")


if __name__ == "__main__":
    main()
