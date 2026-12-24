"""scripts/prepare_data.py on small invented files in the format of the real datasets. No downloads."""

import datetime as dt
import io
import json
import random
import sys
import zipfile

import numpy as np
import pytest
from PIL import Image

import prepare_data
from prepare_data import (
    blocked_classes,
    box_1000,
    class_key,
    dior_sentence_splits,
    official_photo_splits,
    photo_of,
    read_ben,
    read_dior,
    read_vrsbench,
    rows_of_picture,
    split_of,
    unseen_by_v1,
)
from satquery.data import read_training_rows
from satquery.io import make_scene
from satquery.render import RenderSettings, render
from satquery.tasks import describe_view

PATCH = "S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_37_{}"


TENNIS_AND_TOLL = (
    ("tenniscourt", 0, "A tennis court"),
    ("tenniscourt", 400, "A tennis court"),
    ("Expressway-toll-station", 720, "The toll station"),
)


def dior_xml(name: str, objects: tuple[tuple[str, int, str], ...] = TENNIS_AND_TOLL) -> str:
    objects = "".join(
        f"<object><name>{label}</name><bndbox><xmin>{x}</xmin><ymin>80</ymin><xmax>{x + 80}</xmax><ymax>160</ymax></bndbox>"
        f"<description>{text}</description></object>"
        for label, x, text in objects
    )
    size = "<size><width>800</width><height>400</height></size>"
    return f"<annotation><filename>{name}.jpg</filename>{size}{objects}</annotation>"


def vrs_annotation(stem: str, cls: str = "large-ship", sentence: str = "The ship.") -> dict:
    ship = {"referring_sentence": sentence, "obj_cls": cls, "obj_corner": [0.5, -0.1, 0.7, 0.2, 0.4, 0.6, 0.3, 0.3]}
    unnamed = {"obj_cls": "vehicle", "obj_corner": [0, 0, 1, 0, 1, 1, 0, 1]}
    pairs = [{"question": "How many ships are there?", "answer": 1}, {"question": "Is it night?", "answer": ""}]
    return {"image": f"{stem}.png", "objects": [ship, unnamed], "qa_pairs": pairs}


def ben_rows(patch_id: str) -> list[dict]:
    rows = [
        ("bounding box", "reference", "Where is the <ref>inland waters</ref>?", "[0.0 0.5, 0.25 1.0]"),
        ("bounding box", "reference", "Show the <ref>largest connected region of pastures</ref>.", "[0.16 0.0, 0.71 0.59]"),
        ("bounding box", "point", "Box at <point>(0.9, 0.9)</point>.", "[0.8 0.8, 1.0 1.0]"),
        ("binary", "presence", "Is there urban fabric?", "no"),
        ("binary", "area", "Do pastures cover more than 288000 m^2?", "yes"),
        ("mcq", "country", "Which country? a) Austria, b) Ireland, c) Finland, d) Serbia", "a"),
        ("mcq", "presence", "Which is there? a) Urban fabric, b) Moors, heathland and scrub, c) Pastures, d) Crops", "b"),
    ]
    keys = ("type", "category", "input", "output")
    return [{"patch_id": patch_id, **dict(zip(keys, row))} for row in rows]


def image_bytes(size: tuple[int, int], kind: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 90, 30)).save(buffer, kind)
    return buffer.getvalue()


def test_boxes_are_cut_at_the_border():
    assert box_1000(-0.2, 0.1, 0.5, 1.3) == (0, 100, 500, 1000)
    assert box_1000(1.1, 0.1, 1.3, 0.5) is None  # completely outside


def test_dior_and_vrsbench_records():
    dior = read_dior(dior_xml("01269").encode())
    assert dior.objects == {
        "A tennis court": [("tennis court", (0, 200, 100, 400)), ("tennis court", (500, 200, 600, 400))],
        "The toll station": [("expressway toll station", (900, 200, 1000, 400))],
    }
    vrs = read_vrsbench(vrs_annotation("01269_0003"))
    assert vrs.objects == {"The ship.": [("large ship", (300, 0, 700, 600))]}
    assert vrs.questions == [("How many ships are there?", "1")]


def test_cut_outs_of_one_photo_stay_on_one_side():
    """VRSBench contains DIOR photos, so the split must agree between the two datasets."""
    for number in range(200):
        photo = f"{number:05d}"
        splits = {read_dior(dior_xml(photo).encode()).split}
        splits |= {read_vrsbench(vrs_annotation(f"{photo}_{cut:04d}")).split for cut in range(3)}
        assert splits == {split_of(photo)}
    assert 0.05 < sum(split_of(f"{n:05d}") == "val" for n in range(2000)) / 2000 < 0.15


def test_bigearthnet_record(monkeypatch):
    monkeypatch.setattr(prepare_data, "NEGATIVE_SHARE", 1)
    patch_id = PATCH.format(1)
    present = [n for n in prepare_data.BEN_CLASSES if n not in ("urban_fabric", "permanent_crops")]
    picture = read_ben(patch_id, "val", present, ben_rows(patch_id), random.Random(0))
    negative = picture.objects.popitem()
    assert negative in [("Where is the urban fabric?", []), ("Where is the permanent crops?", [])]
    assert picture.objects == {
        "Where is the inland waters?": [("inland waters", (0, 500, 250, 1000))],
        "Show the largest connected region of pastures.": [("pastures", (160, 0, 710, 590))],
    }
    # Options may contain commas; country, square metres and points are left out.
    assert [answer for _, answer in picture.questions] == ["no", "Moors, heathland and scrub"]


def test_prompt_describes_the_picture_as_the_pipeline_does():
    data = np.random.default_rng(0).random((3, 16, 16)).astype("float32")
    scene = make_scene(data, ("B4", "B3", "B2"), "reflectance", "sentinel2", date=dt.date(2017, 6, 13))
    picture = read_ben(PATCH.format(1), "train", [], [], random.Random(0))
    assert picture.view == describe_view(render(scene, RenderSettings("true_color", scene.bands, "separate", ((0, 1),) * 3)))


def test_rows_per_picture_are_limited():
    picture = read_dior(dior_xml("00001").encode())
    picture.objects |= {"third": [("x", (0, 0, 1, 1))], "absent": []}
    picture.questions = [(str(n), "a") for n in range(5)]
    tasks = [row["task"] for row in rows_of_picture(picture, random.Random(0))]
    assert tasks == ["grounding"] * 3 + ["vqa"] * 2  # two present, one absent


def test_dior_sentences_are_numbered_over_the_sorted_files():
    """As the authors' loader: all <object> entries, file after file in sorted order."""
    notes = {"00003": dior_xml("00003"), "00001": dior_xml("00001")}  # three sentences each, not in sorted order
    files = {"train": "0 1 4", "val": "5", "test": "2\n3"}
    assert dior_sentence_splits(notes, files) == {"00001": ["train", "train", "test"], "00003": ["test", "train", "val"]}
    with pytest.raises(ValueError, match="number 5 sentences, not each of the 6"):
        dior_sentence_splits(notes, files | {"val": ""})


def test_a_photo_with_a_test_sentence_is_a_test_photo():
    sentences = {"1": ["train", "test"], "2": ["val", "train"], "3": ["train"], "4": ["train"]}
    assert official_photo_splits(sentences, vrsbench_test_photos=["4", "P0007"]) == {
        "1": "test",
        "2": "val",
        "3": "train",
        "4": "test",  # in VRSBench's test set, so its DIOR-RSVG training sentences are not used
        "P0007": "test",
    }
    # Only DIOR's own sentences in that split are kept.
    picture = read_dior(dior_xml("00001").encode(), "test", ["train", "test", "train"])
    assert list(picture.objects) == ["A tennis court"] and picture.split == "test"


def test_missing_classes_are_asked_only_when_nothing_related_is_annotated():
    assert class_key("Expressway-toll-station") == class_key("expressway toll station") == "expresswaytollstation"
    assert class_key("baseball-diamond") == class_key("baseballfield")
    blocked = blocked_classes([class_key("airplane"), class_key("tenniscourt")])
    assert {"airport", "helicopter", "basketballcourt", "stadium", "vehicle"} <= blocked
    assert not {"windmill", "golffield", "ship", "dam"} & blocked


def test_photos_that_v1_never_saw():
    val, train = next(f"{n:05d}" for n in range(100) if split_of(f"{n:05d}") == "val"), "00001"
    assert split_of(train) == "train"
    assert photo_of(f"images/vrsbench_{val}_0003.jpg") == photo_of(f"images/dior_{val}.jpg") == val
    assert unseen_by_v1(f"images/dior_{val}.jpg") and unseen_by_v1(f"images/vrsbench_{val}_0003.jpg")
    assert not unseen_by_v1(f"images/dior_{train}.jpg") and not unseen_by_v1(f"images/vrsbench_{train}_0000.jpg")
    assert unseen_by_v1("images/vrsbench_P0100_0000.jpg")  # DOTA photos of the test set were never in v1's data
    assert unseen_by_v1(f"images/ben_{PATCH.format(1)}.jpg")  # nor BigEarthNet's test split


def official_dior(n: int) -> tuple[tuple[str, int, str], ...]:
    """Two objects per photo with unique sentences; odd photos have other classes than even ones."""
    if n % 2:
        return (("windmill", 0, f"windmill number {n:03d}"), ("golffield", 400, f"golf field number {n:03d}"))
    return (("tenniscourt", 0, f"tennis court number {n:03d}"), ("Expressway-toll-station", 400, f"toll station number {n:03d}"))


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """40 DIOR photos with official splits by sentence; VRSBench crops of 30 of them and of DOTA photos, with
    some photos in both of its ZIP files; BigEarthNet train, validation and test shards."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    hub = tmp_path / "hub"
    (hub / "data").mkdir(parents=True)
    names = [f"{n:05d}" for n in range(40)]
    sentence_split = {}  # sentence -> official split, numbered as the authors do
    index = {"train": [], "val": [], "test": []}
    with zipfile.ZipFile(hub / "Annotations.zip", "w") as notes, zipfile.ZipFile(hub / "JPEGImages.zip", "w") as pictures:
        for n, name in enumerate(names):
            notes.writestr(f"Annotations/{name}.xml", dior_xml(name, official_dior(n)))
            pictures.writestr(f"JPEGImages/{name}.jpg", image_bytes((800, 400), "JPEG"))
            for k, (_, _, sentence) in enumerate(official_dior(n)):
                number = 2 * n + k
                split = "test" if number % 5 == 0 else "val" if number % 5 == 1 else "train"
                index[split].append(str(number))
                sentence_split[sentence] = split
    for split, numbers in index.items():
        (hub / f"{split}.txt").write_text("\n".join(numbers) + "\n", encoding="utf-8")
    crops = {
        "train": [f"{name}_0000" for name in names[:30]] + [f"P{n:04d}_0000" for n in range(20)],
        "val": [f"{name}_0001" for name in names[20:30]] + [f"P{n:04d}_0000" for n in range(100, 110)],
    }
    for part, stems in crops.items():
        with zipfile.ZipFile(hub / f"Annotations_{part}.zip", "w") as notes, zipfile.ZipFile(hub / f"Images_{part}.zip", "w") as pictures:
            for stem in stems:
                kind = ("windmill", "The windmill.") if stem.startswith("P") else ("large-ship", "The ship.")
                notes.writestr(f"Annotations_{part}/{stem}.json", json.dumps(vrs_annotation(stem, *kind)))
                notes.writestr(f"__MACOSX/Annotations_{part}/._{stem}.json", b"\x00\x05")  # the real file has these
                pictures.writestr(f"Images_{part}/{stem}.png", image_bytes((512, 512)))
    text, patch = [], 0
    for split, shards in (("train", 8), ("validation", 4), ("test", 4)):
        for shard in range(shards):
            rows = []
            for _ in range(12):
                patch += 1
                rows.append({"image": {"bytes": image_bytes((120, 120)), "path": None}, "image_id": PATCH.format(patch), "label_names": ["pastures"]})
                text += ben_rows(PATCH.format(patch))
            pq.write_table(pa.Table.from_pylist(rows), hub / "data" / f"{split}-{shard:05d}-of-{shards:05d}.parquet")
    pq.write_table(pa.Table.from_pylist(text), hub / "BigEarthNet.txt.parquet")
    monkeypatch.setattr(prepare_data, "open_remote", lambda repo, file: open(hub / file, "rb"))
    monkeypatch.setattr(prepare_data, "download", lambda repo, file: str(hub / file))
    return sentence_split


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", *map(str, args)])
    prepare_data.main()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_whole_script(fake_hub, tmp_path, monkeypatch, capsys):
    counts = ("--dior", 40, "--vrsbench", 40, "--bigearthnet", 30)
    run(monkeypatch, "--output", tmp_path / "a", *counts)
    photos = {}
    for split in ("train", "val"):
        path = tmp_path / "a" / f"{split}.jsonl"
        assert read_training_rows(path, "grounding") and read_training_rows(path, "vqa")
        names = {row["images"][0] for row in read_jsonl(path)}
        assert {name.split("/")[1].split("_")[0] for name in names} == {"dior", "vrsbench", "ben"}
        photos[split] = {photo_of(name) for name in names if "ben_" not in name}
        assert all(split_of(photo) == split for photo in photos[split])  # v1's division
    assert not photos["train"] & photos["val"]
    assert not (tmp_path / "a" / "test.jsonl").exists()  # only with --official-splits
    dior_picture = next((tmp_path / "a" / "images").glob("dior_*.jpg"))
    with Image.open(dior_picture) as image:
        assert image.size == (512, 256)  # no larger than a chip

    run(monkeypatch, "--output", tmp_path / "b", *counts)  # the same seed gives the same files
    assert (tmp_path / "a" / "train.jsonl").read_bytes() == (tmp_path / "b" / "train.jsonl").read_bytes()
    with pytest.raises(SystemExit):  # never mixes two runs
        run(monkeypatch, "--output", tmp_path / "a", *counts)
    assert "already holds training data" in capsys.readouterr().err


def request_of(row):
    return row["prompt"]  # the request is inside the prompt; the invented sentences are unique


def test_official_splits_keep_test_photos_out_of_training(fake_hub, tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_data, "NEGATIVE_SHARE", 1.0)
    out = tmp_path / "official"
    run(monkeypatch, "--output", out, "--official-splits", "--dior", 40, "--vrsbench", 80, "--bigearthnet", 30, "--test", 60)
    rows = {split: read_jsonl(out / f"{split}.jsonl") for split in ("train", "val", "test")}
    for split in rows:
        assert read_training_rows(out / f"{split}.jsonl", "grounding")

    # No photo has rows in two files; DIOR and VRSBench share photo numbers.
    photos = {split: {photo_of(row["images"][0]) for row in split_rows} for split, split_rows in rows.items()}
    assert not photos["test"] & (photos["train"] | photos["val"])
    assert not photos["train"] & photos["val"]

    # Every DIOR sentence with objects is used in its official split only, and test photos are DIOR-RSVG's
    # test photos or VRSBench's test crops (Annotations_val.zip).
    for split, split_rows in rows.items():
        for row in split_rows:
            if row["images"][0].startswith("images/dior_") and row["target"]["objects"]:
                sentence = next(s for s in fake_hub if s in request_of(row))
                assert fake_hub[sentence] == split
    test_crops = {f"{n:05d}" for n in range(20, 30)} | {f"P{n:04d}" for n in range(100, 110)}
    vrs_test = {photo_of(r["images"][0]) for r in rows["test"] if r["images"][0].startswith("images/vrsbench_")}
    assert vrs_test == test_crops
    assert {r["images"][0].removeprefix("images/vrsbench_")[:5] for r in rows["train"] + rows["val"]
            if r["images"][0].startswith("images/vrsbench_")}.isdisjoint(test_crops)

    # "Nothing there" rows for all three datasets, never for a class that is annotated in the photo.
    for split in ("train", "test"):
        empty = [row for row in rows[split] if row["task"] == "grounding" and not row["target"]["objects"]]
        assert {row["images"][0].split("/")[1].split("_")[0] for row in empty} == {"dior", "vrsbench", "ben"}
        for row in empty:
            photo = photo_of(row["images"][0])
            if row["images"][0].startswith("images/dior_"):
                asked = next(s for s in fake_hub if s in request_of(row))
                assert (int(photo) % 2) != (int(asked.split()[-1]) % 2)  # odd photos: windmills, even: tennis courts

    # test_unseen_by_v1.jsonl: the test rows of photos that v1 cannot have trained on.
    unseen = read_jsonl(out / "test_unseen_by_v1.jsonl")
    assert unseen == [row for row in rows["test"] if unseen_by_v1(row["images"][0])]
    assert {row["images"][0].split("/")[1].split("_")[0] for row in unseen} >= {"vrsbench", "ben"}
