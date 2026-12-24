"""Build training data for `grounding` and `vqa` from three public datasets on Hugging Face.

    python scripts/prepare_data.py --output /kaggle/working/data --official-splits    # on Kaggle
    uv run python scripts/prepare_data.py --output data --dior 0 --vrsbench 0         # BigEarthNet only

| Dataset     | Pictures                       | Gives            | Licence                              |
|-------------|--------------------------------|------------------|--------------------------------------|
| DIOR-RSVG   | aerial photos, 800 px          | grounding        | CC BY-NC 4.0: non-commercial only    |
| VRSBench    | aerial photos, 512 px          | grounding, vqa   | CC BY 4.0 and CC BY-NC 4.0 both named |
| BigEarthNet | Sentinel-2, 120 px of 10 m     | grounding, vqa   | CC BY 4.0 text, CDLA-Permissive images |

The options give the number of PICTURES per dataset: 90% for train.jsonl, 10% for val.jsonl. A picture
gives at most two rows per task, and a quarter of the pictures also a request for something that is not
there. The pictures are read one by one out of the archives on the server, so the 26 GB of archives are
not downloaded; the annotations are (about 0.5 GB).

No photo is in two files. VRSBench contains photos of DIOR, so both are divided by the number of the
original photo. BigEarthNet keeps its official division, which separates regions.
- Without --official-splits, DIOR and VRSBench photos are divided by a hash of their number (split_of).
  This is how v1 was trained. Do not report scores on the authors' test sets after training on it.
- With --official-splits, the script also writes test.jsonl (--test pictures per dataset) from the
  authors' test sets: DIOR-RSVG's test.txt, VRSBench's Annotations_val.zip and BigEarthNet's test split.
  DIOR-RSVG divides SENTENCES, not photos, so most of its test photos also have training sentences.
  Every photo with a test sentence (or a VRSBench test crop) is a test photo, and its training and
  validation sentences are left out; validation photos lose their training sentences in the same way.
  So test.jsonl holds official test sentences only, but train.jsonl is not the official training set.
  It also writes test_unseen_by_v1.jsonl: the test rows whose photo v1 cannot have seen in training.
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
from functools import partial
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

SPLITS = ("train", "val", "test")
VAL_SHARE = 0.1  # of the pictures of a dataset
ROWS_PER_TASK = 2  # at most, per picture
NEGATIVE_SHARE = 0.25  # pictures that also get a request for something that is not there
PICTURES_PER_GROUP = 10  # neighbours are stored together, so take only a few of each 100
WORKERS = 8

# "Nothing there" requests for DIOR and VRSBench ask for a class that is not annotated in the photo. Annotations
# miss objects, so a class that comes with an annotated one is not asked for either, and vehicles never are.
NEVER_ABSENT = {"vehicle"}
RELATED = (
    {"airport", "airplane", "helicopter", "helipad"},
    {"harbor", "ship", "containercrane"},
    {"bridge", "overpass", "dam", "expresswayservicearea", "expresswaytollstation", "roundabout"},  # roads cross
    {"baseballfield", "basketballcourt", "tenniscourt", "groundtrackfield", "soccerballfield", "stadium", "swimmingpool"},
    {"storagetank", "chimney"},
)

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
    split: str  # "train", "val" or "test"
    view: str  # the line that describes the picture in the prompt
    objects: dict[str, list[tuple[str, Box]]] = field(default_factory=dict)  # request -> (label, box); [] = not there
    questions: list[tuple[str, str]] = field(default_factory=list)  # (question, answer)
    member: str = ""  # path of the picture in the dataset's ZIP file; the ZIP file is named after its first part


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
    """The same photo always gets the same answer, in every dataset and every run. v1 was divided by this."""
    return "val" if zlib.crc32(photo.encode()) % 10 == 0 else "train"


def photo_of(image: str) -> str:
    """The original photo of a picture in images/: DIOR and VRSBench share DIOR's photo numbers."""
    source, rest = Path(image).stem.split("_", 1)
    return rest.rsplit("_", 1)[0] if source == "vrsbench" else rest  # VRSBench: <photo>_<number of the cut-out>


def unseen_by_v1(image: str) -> bool:
    """v1 trained on BigEarthNet's train split, VRSBench's Annotations_train.zip and DIOR-RSVG, divided by split_of."""
    source, photo = Path(image).name.split("_", 1)[0], photo_of(image)
    if source == "ben":
        return True  # v1 never read the test split
    if source == "vrsbench" and photo.startswith("P"):
        return True  # a DOTA photo of Annotations_val.zip; the two ZIP files share no photo, and DIOR-RSVG has no DOTA
    return split_of(photo) == "val"


def class_key(name: str) -> str:
    """One spelling for the classes of both datasets: "Expressway-toll-station" and "expressway toll station"."""
    key = re.sub(r"[^a-z]", "", name.lower())
    return "baseballfield" if key == "baseballdiamond" else key


def blocked_classes(present: Iterable[str]) -> set[str]:
    """Classes that must not be asked for as missing in a photo whose annotations name `present`."""
    blocked = set(NEVER_ABSENT) | set(present)
    for group in RELATED:
        if group & blocked:
            blocked |= group
    return blocked


def add_negative(picture: Picture, pool: dict[str, list[str]], blocked: set[str], rng: random.Random) -> None:
    """Sometimes ask for a class that is not in the picture, with a real sentence about it from another photo.

    `pool` maps a class to sentences of the same split, so the wording looks like the requests that have objects.
    """
    allowed = sorted(set(pool) - blocked)
    if allowed and rng.random() < NEGATIVE_SHARE:
        sentence = rng.choice(pool[rng.choice(allowed)])
        picture.objects.setdefault(sentence, [])


def sentence_pools(pictures: Iterable[Picture]) -> dict[str, dict[str, list[str]]]:
    """split -> class -> sentences that name one object of that class."""
    pools: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for picture in pictures:
        for request, objects in picture.objects.items():
            if len({class_key(label) for label, _ in objects}) == 1:
                pools[picture.split][class_key(objects[0][0])].append(request)
    return pools


def choose(pictures: Sequence[Picture], wanted: dict[str, int], rng: random.Random) -> list[Picture]:
    """`wanted[split]` pictures of each split, among those with at least one object or question."""
    chosen = []
    for split, count in wanted.items():
        candidates = [p for p in pictures if p.split == split and (p.objects or p.questions)]
        chosen += rng.sample(candidates, min(count, len(candidates)))
    return chosen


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


def save_pictures(repo: tuple[str, str], pictures: Iterable[Picture], images: Path, max_size: int) -> None:
    by_file: dict[str, dict[str, Path]] = defaultdict(dict)
    for picture in pictures:
        by_file[picture.member.split("/")[0] + ".zip"][picture.member] = images / picture.name
    for file, members in sorted(by_file.items()):
        save_from_zip(repo, file, members, max_size)


# --- The datasets ----------------------------------------------------------------------------------------


@dataclass
class Photos:
    """What the annotations of DIOR-RSVG and VRSBench together say about each original photo."""

    splits: dict[str, str]  # photo -> split, with --official-splits; other photos are divided by split_of
    classes: dict[str, set[str]]  # photo -> classes annotated in it, in either dataset (class_key)

    def split(self, photo: str) -> str:
        return self.splits.get(photo) or split_of(photo)


def read_dior(xml: bytes, split: str | None = None, sentence_splits: Sequence[str] | None = None) -> Picture:
    """`split`: of the photo, default split_of. `sentence_splits`: the official split of each <object>; if given,
    only the sentences of the photo's own split are kept."""
    root = ElementTree.fromstring(xml)
    stem = Path(root.findtext("filename", "")).stem
    width, height = (float(root.findtext(f"size/{key}", "")) for key in ("width", "height"))
    split = split or split_of(stem)
    picture = Picture(f"dior_{stem}.jpg", split, f"{LEGENDS['rgb']}.", member=f"JPEGImages/{stem}.jpg")
    for number, item in enumerate(root.findall("object")):  # the authors' loader uses findall
        if sentence_splits is not None and sentence_splits[number] != split:
            continue
        x0, y0, x1, y1 = (float(item.findtext(f"bndbox/{key}", "")) for key in ("xmin", "ymin", "xmax", "ymax"))
        name, request = item.findtext("name", ""), item.findtext("description", "").strip()
        box = box_1000(x0 / width, y0 / height, x1 / width, y1 / height)
        if request and box:
            label = DIOR_NAMES.get(name, name.replace("-", " ").lower())
            picture.objects.setdefault(request, []).append((label, box))
    return picture


def dior_sentence_splits(notes: dict[str, bytes], index_files: dict[str, str]) -> dict[str, list[str]]:
    """photo -> the official split of each of its sentences.

    `index_files` maps a split to the text of its file (train.txt ...), which holds sentence numbers. The authors'
    loader (data_loader.py of RSVG-pytorch) numbers the <object> entries of all XML files in sorted path order.
    """
    numbers = [(int(n), split) for split, text in index_files.items() for n in text.split()]
    split_of_number = dict(numbers)
    counts = {photo: len(ElementTree.fromstring(notes[photo]).findall("object")) for photo in sorted(notes)}
    total = sum(counts.values())
    if len(numbers) != total or set(split_of_number) != set(range(total)):
        raise ValueError(f"the split files number {len(numbers)} sentences, not each of the {total} in the annotations once")
    result, start = {}, 0
    for photo, count in counts.items():
        result[photo] = [split_of_number[n] for n in range(start, start + count)]
        start += count
    return result


def official_photo_splits(sentence_splits: dict[str, list[str]], vrsbench_test_photos: Iterable[str]) -> dict[str, str]:
    """Each photo in one split: test if any of its sentences is (or it is in VRSBench's test set), else val if any
    sentence is, else train."""
    splits = {photo: next(s for s in ("test", "val", "train") if s in kinds) for photo, kinds in sentence_splits.items() if kinds}
    splits |= {photo: "test" for photo in vrsbench_test_photos}
    return splits


def read_vrsbench(annotation: dict[str, Any], split: str | None = None, part: str = "train") -> Picture:
    """`part`: the ZIP file (train or val). `split`: of the photo, default split_of."""
    stem = Path(annotation["image"]).stem  # <original photo>_<number of the cut-out>
    split = split or split_of(stem.rsplit("_", 1)[0])
    member = f"Images_{part}/{annotation['image']}"
    picture = Picture(f"vrsbench_{stem}.jpg", split, f"{LEGENDS['rgb']}.", member=member)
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


@dataclass
class AerialNotes:
    """All annotations of DIOR-RSVG and VRSBench. Both are needed to divide either of them by photo."""

    dior: dict[str, bytes]  # photo -> XML
    vrsbench: dict[str, list[dict[str, Any]]]  # "train" or "val" (the ZIP file) -> annotations
    sentence_splits: dict[str, list[str]] | None  # DIOR photo -> official split of each sentence; None: not used
    photos: Photos


def read_aerial_notes(official: bool) -> AerialNotes:
    with zipfile.ZipFile(download(DIOR, "Annotations.zip")) as archive:
        dior = {Path(n).stem: archive.read(n) for n in sorted(archive.namelist()) if n.endswith(".xml")}
    vrsbench = {}
    for part in ("train", "val"):
        with zipfile.ZipFile(download(VRSBENCH, f"Annotations_{part}.zip")) as archive:
            names = sorted(n for n in archive.namelist() if n.startswith(f"Annotations_{part}/") and n.endswith(".json"))
            vrsbench[part] = [json.loads(archive.read(name)) for name in names]

    classes: dict[str, set[str]] = defaultdict(set)
    for photo, xml in dior.items():
        classes[photo] |= {class_key(item.findtext("name", "")) for item in ElementTree.fromstring(xml).iter("object")}
    for annotations in vrsbench.values():
        for annotation in annotations:
            photo = Path(annotation["image"]).stem.rsplit("_", 1)[0]
            classes[photo] |= {class_key(item.get("obj_cls") or "") for item in annotation.get("objects", [])}

    sentence_splits, splits = None, {}
    if official:
        files = {split: Path(download(DIOR, f"{split}.txt")).read_text(encoding="utf-8") for split in SPLITS}
        sentence_splits = dior_sentence_splits(dior, files)
        test_photos = {Path(a["image"]).stem.rsplit("_", 1)[0] for a in vrsbench["val"]}
        splits = official_photo_splits(sentence_splits, test_photos)
    return AerialNotes(dior, vrsbench, sentence_splits, Photos(splits, dict(classes)))


def with_negatives(chosen: list[Picture], everything: list[Picture], photos: Photos, rng: random.Random) -> list[Picture]:
    pools = sentence_pools(everything)
    for picture in chosen:
        add_negative(picture, pools[picture.split], blocked_classes(photos.classes.get(photo_of(picture.name), ())), rng)
    return chosen


def get_dior(notes: AerialNotes, wanted: dict[str, int], images: Path, max_size: int, rng: random.Random) -> list[Picture]:
    splits = notes.sentence_splits or {}
    pictures = [read_dior(xml, notes.photos.split(photo), splits.get(photo)) for photo, xml in notes.dior.items()]
    chosen = with_negatives(choose(pictures, wanted, rng), pictures, notes.photos, rng)
    save_pictures(DIOR, chosen, images, max_size)
    return chosen


def get_vrsbench(notes: AerialNotes, wanted: dict[str, int], images: Path, max_size: int, rng: random.Random) -> list[Picture]:
    """Annotations_val.zip is VRSBench's test set: with --official-splits its crops are the only VRSBench test
    pictures, and crops in Annotations_train.zip of test photos are left out. Without, it is not used."""
    parts = ("train", "val") if notes.sentence_splits is not None else ("train",)
    pictures = []
    for part in parts:
        for annotation in notes.vrsbench[part]:
            split = notes.photos.split(Path(annotation["image"]).stem.rsplit("_", 1)[0])
            if (split == "test") == (part == "val"):
                pictures.append(read_vrsbench(annotation, split, part))
    chosen = with_negatives(choose(pictures, wanted, rng), pictures, notes.photos, rng)
    save_pictures(VRSBENCH, chosen, images, max_size)
    return chosen


def get_ben(wanted: dict[str, int], images: Path, max_size: int, rng: random.Random) -> list[Picture]:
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
    for split, stem, shards in (("train", "train", 8), ("val", "validation", 4), ("test", "test", 4)):
        if wanted.get(split, 0) <= 0:
            continue
        files = [f"data/{stem}-{n:05d}-of-{shards:05d}.parquet" for n in range(shards)]
        groups = [group for part in in_threads(groups_of, files) for group in part]
        needed = min(max(1, round(wanted[split] / PICTURES_PER_GROUP)), len(groups))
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


def check_photos_apart(rows: dict[str, list[dict[str, Any]]]) -> None:
    """Raise if one photo has rows in two files."""
    first: dict[str, str] = {}
    for split, split_rows in rows.items():
        for row in split_rows:
            photo = photo_of(row["images"][0])
            if first.setdefault(photo, split) != split:
                raise RuntimeError(f"photo {photo} is in {first[photo]}.jsonl and {split}.jsonl")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    for task in sorted({row["task"] for row in rows}):  # the same check that train_lora.py makes
        negatives = sum(row["target"] == {"objects": []} for row in rows if row["task"] == task)
        extra = f", {negatives} of them for something that is not there" if task == "grounding" else ""
        print(f"{path}: {len(read_training_rows(path, task))} {task} rows{extra}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=Path, help="new folder for the JSONL files and images/")
    parser.add_argument("--dior", type=int, default=1000, help="number of DIOR-RSVG pictures (default 1000)")
    parser.add_argument("--vrsbench", type=int, default=1000, help="number of VRSBench pictures (default 1000)")
    parser.add_argument("--bigearthnet", type=int, default=1000, help="number of BigEarthNet pictures (default 1000)")
    parser.add_argument("--official-splits", action="store_true", help="divide by the authors' splits; also write test.jsonl")
    parser.add_argument("--test", type=int, default=200, help="test pictures per dataset, with --official-splits (default 200)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="config.yaml", help="for tiling.chip_size, the largest picture size")
    args = parser.parse_args()
    if (args.output / "train.jsonl").exists():
        parser.error(f"{args.output} already holds training data; choose another folder or delete it")

    max_size = load_config(args.config)["tiling"]["chip_size"]
    images = args.output / "images"
    images.mkdir(parents=True, exist_ok=True)
    notes = read_aerial_notes(args.official_splits) if args.dior > 0 or args.vrsbench > 0 else None
    rows: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    sources = (
        ("DIOR-RSVG", partial(get_dior, notes), args.dior),
        ("VRSBench", partial(get_vrsbench, notes), args.vrsbench),
        ("BigEarthNet", get_ben, args.bigearthnet),
    )
    for name, get, count in sources:
        if count <= 0:
            continue
        wanted = {"train": count - round(count * VAL_SHARE), "val": round(count * VAL_SHARE)}
        if args.official_splits:
            wanted["test"] = args.test
        print(f"{name}: reading {sum(wanted.values())} pictures ...", flush=True)
        rng = random.Random(f"{args.seed} {name}")  # changing one count leaves the other datasets as they are
        for picture in get(wanted, images, max_size, rng):
            rows[picture.split] += rows_of_picture(picture, rng)
    check_photos_apart(rows)

    shuffle = random.Random(args.seed)
    for split, split_rows in rows.items():
        if not split_rows:
            if split != "test" or args.official_splits:
                print(f"{split}: no rows, so no {split}.jsonl; ask for more pictures")
            continue
        shuffle.shuffle(split_rows)
        write_rows(args.output / f"{split}.jsonl", split_rows)
    if rows["test"]:
        write_rows(args.output / "test_unseen_by_v1.jsonl", [row for row in rows["test"] if unseen_by_v1(row["images"][0])])


if __name__ == "__main__":
    main()
