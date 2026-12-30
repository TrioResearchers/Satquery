"""scripts/prepare_change_data.py on small invented masks. No downloads."""

import random
import sys

import numpy as np
import pytest
from PIL import Image

import prepare_change_data
from prepare_change_data import KINDS, QUESTIONS, Tile, answer_to, cut_pair, find_boxes, make_row, place_of, rows_of_tiles
from satquery.data import read_training_rows
from satquery.io import make_scene
from satquery.render import RenderSettings, render
from satquery.tasks import describe_view


def mask_with(*boxes, size=512):
    mask = np.zeros((size, size), dtype="uint8")
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = 255
    return mask


def test_buildings_become_boxes_and_specks_are_ignored():
    mask = mask_with((256, 0, 512, 128), (0, 256, 64, 320), (100, 400, 105, 460))
    assert find_boxes(mask, min_side=10) == ([(500, 0, 1000, 250), (0, 500, 125, 625)], 1)
    assert find_boxes(mask_with(), min_side=10) == ([], 0)


@pytest.mark.parametrize(
    ("boxes", "words"),
    [
        ([(0, 0, 100, 100)], "in the top left"),
        ([(600, 700, 900, 900), (800, 600, 900, 700)], "in the bottom right"),
        ([(0, 0, 100, 100), (900, 0, 1000, 100)], "in the top half"),
        ([(900, 0, 1000, 100), (900, 900, 1000, 1000)], "in the right half"),
        ([(0, 0, 100, 100), (900, 900, 1000, 1000)], "in several parts of the image"),
    ],
)
def test_place_of(boxes, words):
    assert place_of(boxes) == words


@pytest.mark.parametrize(
    ("asks", "kind", "answer"),
    [
        ("what", "normal", "New buildings were built."),
        ("what", "swapped", "Buildings were removed."),
        ("what", "no_change", "No change."),
        ("any", "swapped", "Yes, buildings were removed."),
        ("any", "no_change", "No."),
        ("built", "normal", "Yes, new buildings were built."),
        ("built", "swapped", "No, buildings were removed."),
        ("removed", "normal", "No, new buildings were built."),
        ("removed", "swapped", "Yes, buildings were removed."),
        ("removed", "no_change", "No."),
        ("where", "normal", "New buildings were built in the top left."),
    ],
)
def test_the_answer_fits_the_question(asks, kind, answer):
    boxes = [] if kind == "no_change" else [(0, 0, 100, 100), (200, 200, 300, 300)]
    assert answer_to(asks, kind, boxes) == answer


def test_one_building_is_singular():
    assert answer_to("what", "normal", [(0, 0, 9, 9)]) == "A new building was built."
    assert answer_to("removed", "swapped", [(0, 0, 9, 9)]) == "Yes, a building was removed."


def test_tiles_are_cut_from_the_same_place_and_bad_ones_left_out():
    many = [(x, 520 + y, x + 12, 532 + y) for x in range(0, 100, 20) for y in range(0, 80, 20)]  # 20 in tile 2
    mask = Image.fromarray(mask_with((512, 0, 768, 256), (600, 600, 603, 603), *many, size=1024))
    before = Image.new("RGB", (1024, 1024), "black")
    after = Image.fromarray(np.where(np.array(mask)[..., None] > 0, 255, 0).astype("uint8").repeat(3, axis=2))
    tiles = list(cut_pair("train_1", before, after, mask, 512, min_side=10, max_regions=15))
    assert [result for result, _, _ in tiles] == ["no change", "changed", "too many buildings", "only specks"]
    _, tile, (old, new) = tiles[1]
    assert tile == Tile("levir_train_1_1", [(0, 0, 500, 500)])
    assert old.size == new.size == (512, 512)
    assert old.getpixel((10, 10)) == (0, 0, 0) and new.getpixel((10, 10)) == (255, 255, 255)
    with pytest.raises(ValueError, match="different sizes"):
        next(cut_pair("x", before, after.resize((512, 512)), mask, 512, 10, 15))


def test_rows_have_all_kinds_and_a_third_without_change():
    tiles = [Tile(f"levir_train_{i}_0", [(0, 0, 100, 100)] if i % 2 else []) for i in range(200)]
    rows = rows_of_tiles(tiles, None, random.Random(0))
    assert [sum(r["kind"] == k for r in rows) for k in KINDS] == [100, 100, 100]
    for row in rows:
        real_order = row["images"][0].endswith("_before.jpg") and row["images"][1].endswith("_after.jpg")
        assert row["kind"] == "no_change" or real_order == (row["kind"] == "normal")
        assert row["target"]["changed"] == bool(row["target"]["regions"]) == (row["kind"] != "no_change")
    orders = {r["images"][0].rsplit("_", 1)[1] for r in rows if r["kind"] == "no_change"}
    assert orders == {"before.jpg", "after.jpg"}  # the order alone does not give the answer away
    assert len({r["prompt"] for r in rows}) == len(QUESTIONS)
    assert len(rows_of_tiles(tiles, 30, random.Random(0))) == 30


def test_prompt_has_the_same_view_lines_as_the_pipeline():
    bands = ("R", "G", "B")
    picture = render(make_scene(np.zeros((3, 8, 8)), bands, "display", "rgb"), RenderSettings("rgb", bands, "fixed", ((0, 1),) * 3))
    prompt = make_row(Tile("levir_a_0", []), "no_change", random.Random(0))["prompt"]
    assert prompt.splitlines()[0] == f"Media-1: {describe_view(picture, 'before image')}"
    assert prompt.splitlines()[1] == f"Media-2: {describe_view(picture, 'after image')}"


def test_main_writes_files_that_the_trainer_reads(tmp_path, monkeypatch, capsys):
    def pairs(split):
        for i in range(3):
            photo = Image.new("RGB", (1024, 1024), (i, 0, 0))
            yield f"{split}_{i}", photo, photo, Image.fromarray(mask_with((0, 0, 100, 100), size=1024))

    monkeypatch.setattr(prepare_change_data, "read_pairs", pairs)
    monkeypatch.setattr(sys, "argv", ["prepare_change_data.py", "--output", str(tmp_path)])
    prepare_change_data.main()
    for split in ("train", "val", "test"):
        assert len(read_training_rows(tmp_path / f"{split}.jsonl", "change_vqa")) == 9
    assert len(list((tmp_path / "images").iterdir())) == 3 * 2 * (3 + 3)  # unused photos are deleted
    assert "9 rows: 3 normal, 3 swapped, 3 no_change" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        prepare_change_data.main()
