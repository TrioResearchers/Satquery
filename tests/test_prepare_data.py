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
from prepare_data import box_1000, read_ben, read_dior, read_vrsbench, rows_of_picture, split_of
from satquery.data import read_training_rows
from satquery.io import make_scene
from satquery.render import RenderSettings, render
from satquery.tasks import describe_view

PATCH = "S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_37_{}"


def dior_xml(name: str) -> str:
    objects = "".join(
        f"<object><name>{label}</name><bndbox><xmin>{x}</xmin><ymin>80</ymin><xmax>{x + 80}</xmax><ymax>160</ymax></bndbox>"
        f"<description>{text}</description></object>"
        for label, x, text in (
            ("tenniscourt", 0, "A tennis court"),
            ("tenniscourt", 400, "A tennis court"),
            ("Expressway-toll-station", 720, "The toll station"),
        )
    )
    size = "<size><width>800</width><height>400</height></size>"
    return f"<annotation><filename>{name}.jpg</filename>{size}{objects}</annotation>"


def vrs_annotation(stem: str) -> dict:
    ship = {"referring_sentence": "The ship.", "obj_cls": "large-ship", "obj_corner": [0.5, -0.1, 0.7, 0.2, 0.4, 0.6, 0.3, 0.3]}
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


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    hub = tmp_path / "hub"
    (hub / "data").mkdir(parents=True)
    names = [f"{n:05d}" for n in range(40)]
    with zipfile.ZipFile(hub / "Annotations.zip", "w") as notes, zipfile.ZipFile(hub / "JPEGImages.zip", "w") as pictures:
        for name in names:
            notes.writestr(f"Annotations/{name}.xml", dior_xml(name))
            pictures.writestr(f"JPEGImages/{name}.jpg", image_bytes((800, 400), "JPEG"))
    with zipfile.ZipFile(hub / "Annotations_train.zip", "w") as notes, zipfile.ZipFile(hub / "Images_train.zip", "w") as pictures:
        for name in names:
            notes.writestr(f"Annotations_train/{name}_0000.json", json.dumps(vrs_annotation(f"{name}_0000")))
            notes.writestr(f"__MACOSX/Annotations_train/._{name}_0000.json", b"\x00\x05")  # the real file has these
            pictures.writestr(f"Images_train/{name}_0000.png", image_bytes((512, 512)))
    text, patch = [], 0
    for split, shards in (("train", 8), ("validation", 4)):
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
    return hub


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", *map(str, args)])
    prepare_data.main()


def test_whole_script(fake_hub, tmp_path, monkeypatch, capsys):
    counts = ("--dior", 40, "--vrsbench", 40, "--bigearthnet", 30)
    run(monkeypatch, "--output", tmp_path / "a", *counts)
    photos = {}
    for split in ("train", "val"):
        path = tmp_path / "a" / f"{split}.jsonl"
        assert read_training_rows(path, "grounding") and read_training_rows(path, "vqa")
        names = {json.loads(line)["images"][0] for line in path.read_text(encoding="utf-8").splitlines()}
        assert {name.split("/")[1].split("_")[0] for name in names} == {"dior", "vrsbench", "ben"}
        photos[split] = {name.split("_")[1].removesuffix(".jpg") for name in names if "ben_" not in name}
    assert not photos["train"] & photos["val"]
    with Image.open(tmp_path / "a" / "images" / "dior_00001.jpg") as image:
        assert image.size == (512, 256)  # no larger than a chip

    run(monkeypatch, "--output", tmp_path / "b", *counts)  # the same seed gives the same files
    assert (tmp_path / "a" / "train.jsonl").read_bytes() == (tmp_path / "b" / "train.jsonl").read_bytes()
    with pytest.raises(SystemExit):  # never mixes two runs
        run(monkeypatch, "--output", tmp_path / "a", *counts)
    assert "already holds training data" in capsys.readouterr().err
