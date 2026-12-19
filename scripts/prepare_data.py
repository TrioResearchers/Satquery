"""Build training data for `grounding` and `vqa` from three public datasets on Hugging Face.

    python scripts/prepare_data.py --output /kaggle/working/data                  # on Kaggle
    uv run python scripts/prepare_data.py --output data --dior 0 --vrsbench 0     # BigEarthNet only

| Dataset     | Pictures                       | Gives            | Licence                              |
|-------------|--------------------------------|------------------|--------------------------------------|
| DIOR-RSVG   | aerial photos, 800 px          | grounding        | CC BY-NC 4.0: non-commercial only    |
| VRSBench    | aerial photos, 512 px          | grounding, vqa   | CC BY 4.0 and CC BY-NC 4.0 both named |
| BigEarthNet | Sentinel-2, 120 px of 10 m     | grounding, vqa   | CC BY 4.0 text, CDLA-Permissive images |

The options give the number of PICTURES per dataset. A picture gives at most two rows per task. The
pictures are read one by one out of the archives on the server, so the 14 GB of archives are not
downloaded; the annotations are (about 0.5 GB).

Validation pictures (about 10%) come from other places than the training pictures:
- VRSBench contains photos of DIOR. Both are divided by the number of the original photo, so a photo
  cannot be in the training rows of one and the validation rows of the other.
- BigEarthNet keeps its official division, which separates regions.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import random
import re
import zipfile
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from PIL import Image

from satquery.config import load_config
from satquery.data import read_training_rows
from satquery.render import LEGENDS
from satquery.tasks import build_prompt

# Dataset repositories with the revision that this script was checked against.
DIOR = ("LittleCollections/DIOR-RSVG", "eb2f30ed381fcfde2c3296521e820d40528a8c3a")  # a copy of the authors' files
VRSBENCH = ("xiang709/VRSBench", "6cee2968fd752a6d51c6cb2d18dded2bc0baa218")
BEN_TEXT = ("BIFOLD-BigEarthNetv2-0/BigEarthNet.txt", "ca9abaacca39e8cc1e32d8b2555ce20d37f14b68")
BEN_IMAGES = ("timm/bigearthnet-v2-rgb", "edb997737d3888abe5257c71d8e4fabc3c8ec34d")

ROWS_PER_TASK = 2  # at most, per picture
NEGATIVE_SHARE = 0.2  # BigEarthNet pictures that also get a request for something that is not there
PICTURES_PER_GROUP = 10  # neighbours are stored together, so take only a few of each 100
WORKERS = 8

DIOR_NAMES = {
    "baseballfield": "baseball field",
    "basketballcourt": "basketball court",
    "golffield": "golf field",
    "groundtrackfield": "ground track field",
    "storagetank": "storage tank",
    "tenniscourt": "tennis court",
    "trainstation": "train station",
}
# Class name in the pictures' labels -> wording in the questions.
BEN_CLASSES = {
    "agriculture_with_natural_vegetation": "land principally occupied by agriculture with significant areas of natural vegetation",
    "agro_forestry_areas": "agro-forestry areas",
    "arable_land": "arable land",
    "beaches_dunes_sands": "beaches, dunes, or sands",
    "broad_leaved_forest": "broad-leaved forest",
    "coastal_wetlands": "coastal wetlands",
    "complex_cultivation_patterns": "complex cultivation patterns",
    "coniferous_forest": "coniferous forest",
    "industrial_commercial_units": "industrial or commercial units",
    "inland_waters": "inland waters",
    "inland_wetlands": "inland wetlands",
    "marine_waters": "marine waters",
    "mixed_forest": "mixed forest",
    "moors_heathland_sclerophyllous_vegetation": "moors, heathland, or sclerophyllous vegetation",
    "natural_grassland_sparse_vegetation": "natural grasslands or sparsely vegetated areas",
    "pastures": "pastures",
    "permanent_crops": "permanent crops",
    "transitional_woodland_shrub": "transitional woodlands or shrubs",
    "urban_fabric": "urban fabric",
}
# Left out: country, climate zone and season, which teach guessing, and boxes asked for by a point.
BEN_VQA = ("presence", "count", "area", "adjacency", "relative pos")

Box = tuple[int, int, int, int]


@dataclass
class Picture:
    """One picture and everything that is asked about it."""

    name: str  # file name below images/
    split: str  # "train" or "val"
    view: str  # the line that describes the picture in the prompt
    objects: dict[str, list[tuple[str, Box]]] = field(default_factory=dict)  # request -> (label, box)
    questions: list[tuple[str, str]] = field(default_factory=list)  # (question, answer)


# --- Small helpers ---------------------------------------------------------------------------------------


def open_remote(repo: tuple[str, str], file: str) -> Any:
    """A file on the Hub that can be read in parts without downloading it."""
    from huggingface_hub import HfFileSystem

    return HfFileSystem().open(f"datasets/{repo[0]}@{repo[1]}/{file}", "rb", block_size=2**19)


def download(repo: tuple[str, str], file: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo[0], file, repo_type="dataset", revision=repo[1])


def in_threads(work: Callable[[Any], Any], jobs: Iterable[Any]) -> list[Any]:
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(work, jobs))


def box_1000(x0: float, y0: float, x1: float, y1: float) -> Box | None:
    """Fractions of the picture size -> 0-1000, cut at the border. None if nothing is left."""
    box = tuple(round(min(max(v, 0.0), 1.0) * 1000) for v in (x0, y0, x1, y1))
    return box if box[0] < box[2] and box[1] < box[3] else None


def split_of(photo: str) -> str:
    """The same photo always gets the same answer, in every dataset and every run."""
    return "val" if zlib.crc32(photo.encode()) % 10 == 0 else "train"


def save_picture(data: bytes, path: Path, max_size: int) -> None:
    """Store a picture no larger than the chips that the pipeline shows to the VLM."""
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB")
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        image.save(path, quality=95, subsampling=0)


def save_from_zip(repo: tuple[str, str], file: str, members: dict[str, Path], max_size: int) -> None:
    """Save some pictures of a remote ZIP file. `members` maps names in the ZIP file to target paths."""

    def work(part: Sequence[str]) -> None:
        with open_remote(repo, file) as remote, zipfile.ZipFile(remote) as archive:
            for name in part:
                save_picture(archive.read(name), members[name], max_size)

    names = sorted(members)
    in_threads(work, [part for n in range(WORKERS) if (part := names[n::WORKERS])])


# --- The datasets ----------------------------------------------------------------------------------------


def read_dior(xml: bytes) -> Picture:
    root = ElementTree.fromstring(xml)
    file = root.findtext("filename", "")
    width, height = (float(root.findtext(f"size/{key}", "")) for key in ("width", "height"))
    picture = Picture(f"dior_{Path(file).stem}.jpg", split_of(Path(file).stem), f"{LEGENDS['rgb']}.")
    for item in root.iter("object"):
        x0, y0, x1, y1 = (float(item.findtext(f"bndbox/{key}", "")) for key in ("xmin", "ymin", "xmax", "ymax"))
        name, request = item.findtext("name", ""), item.findtext("description", "").strip()
        box = box_1000(x0 / width, y0 / height, x1 / width, y1 / height)
        if request and box:
            label = DIOR_NAMES.get(name, name.replace("-", " ").lower())
            picture.objects.setdefault(request, []).append((label, box))
    return picture


def read_vrsbench(annotation: dict[str, Any]) -> Picture:
    stem = Path(annotation["image"]).stem  # <original photo>_<number of the cut-out>
    picture = Picture(f"vrsbench_{stem}.jpg", split_of(stem.rsplit("_", 1)[0]), f"{LEGENDS['rgb']}.")
    for item in annotation.get("objects", []):
        request, corners = (item.get("referring_sentence") or "").strip(), item.get("obj_corner") or []
        if not request or len(corners) != 8:
            continue
        xs, ys = corners[::2], corners[1::2]  # a rotated rectangle; the VLM writes upright boxes
        if box := box_1000(min(xs), min(ys), max(xs), max(ys)):
            picture.objects.setdefault(request, []).append((item["obj_cls"].replace("-", " "), box))
    for pair in annotation.get("qa_pairs", []):
        question, answer = str(pair.get("question") or "").strip(), str(pair.get("answer") or "").strip()
        if question and answer:
            picture.questions.append((question, answer))
    return picture


def read_ben(patch_id: str, split: str, classes: Sequence[str], rows: list[dict[str, str]], rng: random.Random) -> Picture:
    """`rows` are the BigEarthNet.txt rows of this patch, `classes` all land-cover classes in it."""
    date = dt.datetime.strptime(patch_id.split("_")[2][:8], "%Y%m%d").date()
    picture = Picture(f"ben_{patch_id}.jpg", split, f"{LEGENDS['true_color']}, {date.isoformat()}.")
    negatives = []
    absent = [wording for name, wording in BEN_CLASSES.items() if name not in classes]
    for row in rows:
        text, answer = row["input"].strip(), row["output"].strip()
        if row["category"] == "reference":
            wording = re.search(r"<ref>(.*?)</ref>", text)[1]
            box = box_1000(*(float(v) for v in re.findall(r"[\d.]+", answer)))  # x and y from the top left
            if box:
                label = re.sub(r"^(largest|smallest) .*?(patch|area|region) of ", "", wording)
                picture.objects.setdefault(re.sub(r"</?ref>", "", text), []).append((label, box))
            if wording in BEN_CLASSES.values() and absent:
                # The same sentence about a missing class, so that the wording does not give the answer away.
                negatives.append(text.replace(f"<ref>{wording}</ref>", rng.choice(absent)))
        elif row["category"] in BEN_VQA and "m^2" not in text:
            if row["type"] == "mcq":  # answer with the text of the option, not with its letter
                options = re.split(r",?\s*\b[a-d]\) ", text)[1:]
                answer = options["abcd".index(answer)].strip()
            picture.questions.append((text, answer))
    if negatives and rng.random() < NEGATIVE_SHARE:
        picture.objects[rng.choice(negatives)] = []
    return picture


def get_dior(count: int, images: Path, max_size: int, rng: random.Random) -> list[Picture]:
    with zipfile.ZipFile(download(DIOR, "Annotations.zip")) as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".xml"))
        chosen = rng.sample(names, min(count, len(names)))
        pictures = [read_dior(archive.read(name)) for name in chosen]
    members = {f"JPEGImages/{p.name.removeprefix('dior_')}": images / p.name for p in pictures}
    save_from_zip(DIOR, "JPEGImages.zip", members, max_size)
    return pictures


def get_vrsbench(count: int, images: Path, max_size: int, rng: random.Random) -> list[Picture]:
    with zipfile.ZipFile(download(VRSBENCH, "Annotations_train.zip")) as archive:
        names = sorted(n for n in archive.namelist() if n.startswith("Annotations_train/") and n.endswith(".json"))
        chosen = rng.sample(names, min(count, len(names)))
        annotations = [json.loads(archive.read(name)) for name in chosen]
    pictures = [read_vrsbench(a) for a in annotations]
    members = {f"Images_train/{a['image']}": images / p.name for a, p in zip(annotations, pictures)}
    save_from_zip(VRSBENCH, "Images_train.zip", members, max_size)
    return pictures


def get_ben(count: int, images: Path, max_size: int, rng: random.Random) -> list[Picture]:
    import pyarrow.parquet as pq

    def groups_of(file: str) -> list[tuple[str, int]]:
        with open_remote(BEN_IMAGES, file) as remote:
            return [(file, n) for n in range(pq.ParquetFile(remote).num_row_groups)]

    def fetch(job: tuple[str, int, int, str]) -> list[tuple[str, str, list[str]]]:
        file, group, seed, split = job
        with open_remote(BEN_IMAGES, file) as remote:
            table = pq.ParquetFile(remote).read_row_group(group, columns=["image", "image_id", "label_names"])
        rows = table.to_pylist()
        rows = random.Random(seed).sample(rows, min(PICTURES_PER_GROUP, len(rows)))
        for row in rows:
            save_picture(row["image"]["bytes"], images / f"ben_{row['image_id']}.jpg", max_size)
        return [(row["image_id"], split, row["label_names"]) for row in rows]

    jobs = []
    for split, stem, shards, share in (("train", "train", 8, 0.9), ("val", "validation", 4, 0.1)):
        files = [f"data/{stem}-{n:05d}-of-{shards:05d}.parquet" for n in range(shards)]
        groups = [group for part in in_threads(groups_of, files) for group in part]
        needed = min(max(1, round(count * share / PICTURES_PER_GROUP)), len(groups))
        jobs += [(*group, rng.randrange(2**32), split) for group in rng.sample(groups, needed)]
    found = [patch for part in in_threads(fetch, jobs) for patch in part]

    columns = ["patch_id", "input", "output", "type", "category"]
    wanted = [("patch_id", "in", [patch_id for patch_id, _, _ in found])]
    rows_of = defaultdict(list)
    for row in pq.read_table(download(BEN_TEXT, "BigEarthNet.txt.parquet"), columns=columns, filters=wanted).to_pylist():
        rows_of[row["patch_id"]].append(row)
    return [read_ben(patch_id, split, classes, rows_of[patch_id], rng) for patch_id, split, classes in found]


# --- Writing ---------------------------------------------------------------------------------------------


def rows_of_picture(picture: Picture, rng: random.Random) -> list[dict[str, Any]]:
    """At most ROWS_PER_TASK rows per task, plus the request for a missing class if there is one."""
    present = [request for request, objects in picture.objects.items() if objects]
    missing = [request for request, objects in picture.objects.items() if not objects]
    rows = []
    for request in rng.sample(present, min(ROWS_PER_TASK, len(present))) + missing:
        objects = [{"label": label, "bbox_2d": list(box)} for label, box in picture.objects[request]]
        rows.append(("grounding", request, {"objects": objects}))
    for question, answer in rng.sample(picture.questions, min(ROWS_PER_TASK, len(picture.questions))):
        rows.append(("vqa", question, {"answer": answer}))
    return [
        {
            "images": [f"images/{picture.name}"],
            "task": task,
            "prompt": build_prompt(task, text, [picture.view]),
            "target": target,
        }
        for task, text, target in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=Path, help="new folder for train.jsonl, val.jsonl and images/")
    parser.add_argument("--dior", type=int, default=1000, help="number of DIOR-RSVG pictures (default 1000)")
    parser.add_argument("--vrsbench", type=int, default=1000, help="number of VRSBench pictures (default 1000)")
    parser.add_argument("--bigearthnet", type=int, default=1000, help="number of BigEarthNet pictures (default 1000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="config.yaml", help="for tiling.chip_size, the largest picture size")
    args = parser.parse_args()
    if (args.output / "train.jsonl").exists():
        parser.error(f"{args.output} already holds training data; choose another folder or delete it")

    max_size = load_config(args.config)["tiling"]["chip_size"]
    images = args.output / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    sources = (("DIOR-RSVG", get_dior, args.dior), ("VRSBench", get_vrsbench, args.vrsbench), ("BigEarthNet", get_ben, args.bigearthnet))
    for name, get, count in sources:
        if count <= 0:
            continue
        print(f"{name}: reading {count} pictures ...", flush=True)
        rng = random.Random(f"{args.seed} {name}")  # changing one count leaves the other datasets as they are
        for picture in get(count, images, max_size, rng):
            rows[picture.split] += rows_of_picture(picture, rng)

    shuffle = random.Random(args.seed)
    for split, split_rows in rows.items():
        if not split_rows:
            print(f"{split}: no rows, so no {split}.jsonl; ask for more pictures")
            continue
        shuffle.shuffle(split_rows)
        path = args.output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in split_rows), encoding="utf-8")
        for task in sorted({row["task"] for row in split_rows}):  # the same check that train_lora.py makes
            print(f"{path}: {len(read_training_rows(path, task))} {task} rows")


if __name__ == "__main__":
    main()
