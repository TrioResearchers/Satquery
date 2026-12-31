"""Build training and test data for `fusion` (one radar and one optical picture of the same place).

    python scripts/prepare_fusion_data.py --output /kaggle/working/data_fusion

Source: BigEarthNet v2 pictures with the questions of BigEarthNet.txt, repackaged as
`isp-uv-es/bigearthnet-v2-txt-taco` on Hugging Face (CDLA-Permissive-1.0; the questions are CC BY 4.0).
The whole dataset is 95 GB, but it is not downloaded: the two index files are (265 MB), and then only the bytes
of the chosen pairs are read (about 175 kB per pair).

The same questions are written in several forms, so that we can see whether radar helps:

| File                    | Pictures                                 | `task`   |
|-------------------------|------------------------------------------|----------|
| {split}_fusion.jsonl    | radar, optical                           | `fusion` |
| {split}_optical.jsonl   | optical                                  | `vqa`    |
| {split}_radar.jsonl     | radar                                    | `vqa`    |
| {split}_wrong_radar.jsonl | radar of ANOTHER place, the real optical | `fusion` (val and bench only) |

`split` is train, val or bench. Line n asks the same question in every file of a split. `bench` is the split
that the authors of BigEarthNet.txt checked by hand: use it only for the final scores, and `val` for every choice.

The targets have no `views_used`: the dataset does not say which picture supports an answer, and a made-up value
would teach the model to make that claim. The parser then returns an empty `views_used`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from prepare_data import BEN_VQA, WORKERS, download  # the same question types as for vqa

from satquery.config import load_config
from satquery.data import read_training_rows
from satquery.io import Scene, make_scene
from satquery.pipeline import choose_render_settings
from satquery.render import Rendering, render
from satquery.tasks import build_prompt, describe_view

SOURCE = ("isp-uv-es/bigearthnet-v2-txt-taco", "652ff420ce3de3971eaa10bf1e61d776da30fed3")
SPLITS = {"train": "train", "val": "validation", "bench": "bench"}  # our name -> the dataset's name
QUESTIONS = {"train": 2, "val": 1, "bench": 1}  # at most, per pair


@dataclass
class Pair:
    split: str
    patch_id: str
    radar_date: dt.date
    optical_date: dt.date
    questions: list[tuple[str, str]]  # (question, answer)
    file: str = ""  # ZIP file on the Hub
    radar_at: tuple[int, int] = (0, 0)  # (offset, size) in that file
    optical_at: tuple[int, int] = (0, 0)


def usable_questions(row: dict[str, Any]) -> list[tuple[str, str]]:
    """The short questions about land cover, as in prepare_data.py. Options are answered with their text."""
    columns = ("ml:prompts", "ml:responses", "ml:annotation_types", "ml:annotation_categories")
    found = []
    for text, answer, kind, category in zip(*(row[c] for c in columns), strict=True):
        text, answer = text.strip(), answer.strip()
        if category not in BEN_VQA or "m^2" in text:
            continue
        if kind == "mcq":
            options = re.split(r",?\s*\b[a-d]\) ", text)[1:]
            answer = options["abcd".index(answer)].strip()
        found.append((text, answer))
    return found


def choose_pairs(index: Path, places: Path, wanted: dict[str, int], rng: random.Random) -> list[Pair]:
    """Pick random pairs of each split, with their questions and their position in the ZIP files."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    ids = pq.read_table(index, columns=["internal:current_id", "ml:split_original"]).to_pydict()
    by_split = defaultdict(list)
    for number, split in zip(ids["internal:current_id"], ids["ml:split_original"]):
        by_split[split].append(number)
    split_of = {}
    for split, count in wanted.items():
        available = sorted(by_split[SPLITS[split]])
        if count > len(available):
            print(f"{split}: only {len(available)} pairs exist, {count} were asked for")
        split_of |= dict.fromkeys(rng.sample(available, min(count, len(available))), split)

    def chosen_rows(path: Path, key: str, columns: list[str]) -> Any:
        file = pq.ParquetFile(path)
        numbers = None
        for group in range(file.num_row_groups):  # one group at a time: the questions are large
            table = file.read_row_group(group, columns=[key, *columns])
            if numbers is None:
                import pyarrow as pa

                numbers = pa.array(sorted(split_of), type=table[key].type)
            yield from table.filter(pc.is_in(table[key], value_set=numbers)).to_pylist()

    pairs = {}
    columns = ["ml:patch_id", "ml:s1_datetime", "ml:s2_datetime", "ml:prompts", "ml:responses"]
    for row in chosen_rows(index, "internal:current_id", [*columns, "ml:annotation_types", "ml:annotation_categories"]):
        split, questions = split_of[row["internal:current_id"]], usable_questions(row)
        questions = rng.sample(questions, min(QUESTIONS[split], len(questions)))
        dates = row["ml:s1_datetime"].date(), row["ml:s2_datetime"].date()
        pairs[row["internal:current_id"]] = Pair(split, row["ml:patch_id"], *dates, questions)
    columns = ["internal:relative_path", "internal:offset", "internal:size", "internal:source_file"]
    for row in chosen_rows(places, "internal:parent_id", columns):
        pair, name = pairs[row["internal:parent_id"]], row["internal:relative_path"].rsplit("/", 1)[1]
        pair.file = row["internal:source_file"]
        if name == "s1.tif":
            pair.radar_at = (row["internal:offset"], row["internal:size"])
        elif name == "s2_10m.tif":
            pair.optical_at = (row["internal:offset"], row["internal:size"])
    found = [pair for pair in pairs.values() if pair.questions]
    if incomplete := [p.patch_id for p in found if not (p.radar_at[1] and p.optical_at[1])]:
        raise RuntimeError(f"{len(incomplete)} pairs have no position in the ZIP files, for example {incomplete[0]}")
    rng.shuffle(found)
    return found


def read_bytes(file: str, start: int, end: int) -> bytes:
    from huggingface_hub import HfFileSystem

    # Without a cache, only the wanted bytes are read. huggingface_hub waits and retries when the Hub limits us.
    with HfFileSystem().open(f"datasets/{SOURCE[0]}@{SOURCE[1]}/{file}", "rb", cache_type="none") as remote:
        remote.seek(start)
        return remote.read(end - start)


def read_tiff(data: bytes, bands: int) -> np.ndarray:
    from rasterio.io import MemoryFile

    with MemoryFile(data) as memory, memory.open() as tiff:
        if tiff.count != bands:
            raise ValueError(f"expected {bands} bands, found {tiff.count}")
        return tiff.read()


def read_scenes(pair: Pair) -> tuple[Scene, Scene]:
    """The radar and the optical picture. They are stored next to each other, so one request reads both."""
    start = min(pair.radar_at[0], pair.optical_at[0])
    end = max(sum(pair.radar_at), sum(pair.optical_at))
    data = read_bytes(pair.file, start, end)
    radar, optical = (
        read_tiff(data[at - start : at - start + size], bands)
        for (at, size), bands in ((pair.radar_at, 2), (pair.optical_at, 4))
    )
    return (
        make_scene(radar, ("VV", "VH"), "dB", "sentinel1", date=pair.radar_date, source=pair.patch_id),
        # BigEarthNet is older than processing baseline 04.00, so there is no offset to add.
        make_scene(optical / 10000, ("B2", "B3", "B4", "B8"), "reflectance", "sentinel2", date=pair.optical_date,
                   source=pair.patch_id),
    )


def draw(scenes: tuple[Scene, Scene], cfg: dict[str, Any]) -> list[Rendering]:
    """The pictures that the pipeline would show for this pair: radar first, then optical."""
    return [render(s, settings) for s, settings in zip(scenes, choose_render_settings(scenes, cfg["render"]))]


def rows_of_pair(pair: Pair, views: list[Rendering]) -> dict[str, list[dict[str, Any]]]:
    radar, optical = (f"images/ben_{pair.patch_id}_{sensor}.png" for sensor in ("s1", "s2"))
    both = [describe_view(v, role) for v, role in zip(views, ("sar image", "optical image"))]
    alone = [describe_view(v) for v in views]
    rows: dict[str, list[dict[str, Any]]] = {"fusion": [], "optical": [], "radar": []}
    for question, answer in pair.questions:
        for form, task, images, lines in (
            ("fusion", "fusion", [radar, optical], both),
            ("optical", "vqa", [optical], alone[1:]),
            ("radar", "vqa", [radar], alone[:1]),
        ):
            prompt = build_prompt(task, question, lines)
            rows[form].append({"images": images, "task": task, "prompt": prompt, "target": {"answer": answer}})
    return rows


def with_wrong_radar(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every row gets the radar picture of the next row. The prompt and the target stay the same."""
    radars = [row["images"][0] for row in rows]
    moved = [{**row, "images": [other, row["images"][1]]} for row, other in zip(rows, radars[1:] + radars[:1])]
    if any(new["images"][0] == old["images"][0] for new, old in zip(moved, rows)):
        raise RuntimeError("a row kept its own radar picture; use one question per pair and at least two pairs")
    return moved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=Path, help="new folder for the JSONL files and images/")
    parser.add_argument("--train", type=int, default=4000, help="number of training pairs, two questions each (default 4000)")
    parser.add_argument("--val", type=int, default=800, help="number of validation pairs, one question each (default 800)")
    parser.add_argument("--bench", type=int, default=1082, help="number of test pairs, one question each (default: all 1082)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"{args.output} is not empty; choose another folder or delete it")

    cfg = load_config(args.config)
    index, places = (Path(download(SOURCE, f".tacocat/{name}.parquet")) for name in ("sample", "children"))
    wanted = {"train": args.train, "val": args.val, "bench": args.bench}
    pairs = choose_pairs(index, places, wanted, random.Random(args.seed))
    (args.output / "images").mkdir(parents=True, exist_ok=True)

    def make(pair: Pair) -> dict[str, list[dict[str, Any]]]:
        views = draw(read_scenes(pair), cfg)
        for view, sensor in zip(views, ("s1", "s2")):
            view.image.save(args.output / f"images/ben_{pair.patch_id}_{sensor}.png")
        return rows_of_pair(pair, views)

    print(f"reading {len(pairs)} pairs ...", flush=True)
    files: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with ThreadPoolExecutor(WORKERS) as pool:
        for number, (pair, rows) in enumerate(zip(pairs, pool.map(make, pairs)), start=1):
            for form, form_rows in rows.items():
                files[pair.split, form] += form_rows
            if number % 500 == 0:
                print(f"{number}/{len(pairs)} pairs", flush=True)
    for split in ("val", "bench"):
        if len(files[split, "fusion"]) > 1:
            files[split, "wrong_radar"] = with_wrong_radar(files[split, "fusion"])

    for (split, form), rows in files.items():
        if not rows:
            continue
        path = args.output / f"{split}_{form}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        checked = read_training_rows(path, rows[0]["task"])  # the same check that train_lora.py makes
        answers = Counter(row["target"]["answer"].lower() for row in rows).most_common(3)
        print(f"{path}: {len(checked)} rows, most common answers {answers}")


if __name__ == "__main__":
    main()
