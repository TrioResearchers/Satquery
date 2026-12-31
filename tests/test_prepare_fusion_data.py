"""prepare_fusion_data.py and compare_fusion.py with a small fake dataset; no network and no model."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import compare_fusion
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from eval_adapter import evaluate
from PIL import Image
from rasterio.io import MemoryFile

import prepare_fusion_data as fusion
from satquery.pipeline import Pipeline

ROOT = Path(__file__).parents[1]
SPLIT_NAMES = ["train"] * 6 + ["validation"] * 3 + ["bench"] * 4 + ["test"] * 2


def tiff(values: np.ndarray) -> bytes:
    with MemoryFile() as memory:
        with memory.open(driver="GTiff", count=values.shape[0], height=120, width=120, dtype=values.dtype) as file:
            file.write(values)
        return memory.read()


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The two index files and one 'ZIP file'. Picture n has its own brightness."""
    rng, blob, samples, children = np.random.default_rng(0), b"header", [], []
    for n, split in enumerate(SPLIT_NAMES):
        samples.append({
            "internal:current_id": n, "ml:split_original": split, "ml:patch_id": f"S2A_MSIL2A_{n}",
            "ml:s1_datetime": dt.datetime(2017, 6, 1, 5), "ml:s2_datetime": dt.datetime(2017, 6, 2, 10),
            "ml:prompts": [f"Is there water in {n}?", "Which one? a) pastures, b) arable land", "Which country?", "How many m^2?"],
            "ml:responses": ["yes", "b", "Finland", "100"],
            "ml:annotation_types": ["binary", "mcq", "mcq", "binary"],
            "ml:annotation_categories": ["presence", "presence", "country", "area"],
        })
        pictures = {
            "s1.tif": rng.normal(-12 - n, 3, (2, 120, 120)).astype("float32"),
            "s2_10m.tif": rng.integers(100, 3000, (4, 120, 120)).astype("uint16"),
            "s2_20m.tif": np.zeros((6, 120, 120), "uint16"),
        }
        for name, values in pictures.items():
            data = tiff(values)
            children.append({"internal:parent_id": n, "internal:relative_path": f"{n}/{name}", "internal:offset": len(blob),
                             "internal:size": len(data), "internal:source_file": "part.zip"})
            blob += data + b"gap"
    folder = tmp_path / "hub"
    folder.mkdir()
    pq.write_table(pa.Table.from_pylist(samples), folder / "sample.parquet", row_group_size=4)
    pq.write_table(pa.Table.from_pylist(children), folder / "children.parquet", row_group_size=7)
    monkeypatch.setattr(fusion, "download", lambda repo, file: str(folder / Path(file).name))
    monkeypatch.setattr(fusion, "read_bytes", lambda file, start, end: blob[start:end])
    return tmp_path


def build(folder: Path, monkeypatch: pytest.MonkeyPatch, train: int = 5, val: int = 2) -> dict[str, list[dict]]:
    monkeypatch.setattr(sys, "argv", ["x", "--output", str(folder), "--train", str(train), "--val", str(val), "--bench", "99",
                                      "--config", str(ROOT / "config.yaml")])
    fusion.main()
    return {p.stem: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()] for p in folder.glob("*.jsonl")}


def test_files_ask_the_same_questions_and_splits_stay_apart(dataset, monkeypatch) -> None:
    files = build(dataset / "out", monkeypatch)
    assert {name: len(rows) for name, rows in files.items()} == {
        **{f"train_{form}": 10 for form in ("fusion", "optical", "radar")},
        **{f"val_{form}": 2 for form in ("fusion", "optical", "radar", "wrong_radar")},
        **{f"bench_{form}": 4 for form in ("fusion", "optical", "radar", "wrong_radar")},
    }
    for split in ("train", "val", "bench"):
        for both, optical, radar in zip(*(files[f"{split}_{form}"] for form in ("fusion", "optical", "radar"))):
            assert both["images"] == radar["images"] + optical["images"]
            assert both["target"] == optical["target"] == radar["target"]
            assert both["target"]["answer"] in ("yes", "arable land")  # no country, no m^2, no option letter
    used = {split: {r["images"][0] for r in files[f"{split}_fusion"]} for split in ("train", "val", "bench")}
    assert not (used["train"] & used["val"] or used["train"] & used["bench"] or used["val"] & used["bench"])


def test_wrong_radar_changes_only_the_radar_picture(dataset, monkeypatch) -> None:
    files = build(dataset / "out", monkeypatch)
    for right, wrong in zip(files["bench_fusion"], files["bench_wrong_radar"]):
        assert right["images"][0] != wrong["images"][0] and right["images"][1] == wrong["images"][1]
        assert (right["prompt"], right["target"]) == (wrong["prompt"], wrong["target"])


def test_only_the_bench_split_can_be_made(dataset, monkeypatch) -> None:
    files = build(dataset / "out", monkeypatch, train=0, val=0)
    assert set(files) == {f"bench_{form}" for form in ("fusion", "optical", "radar", "wrong_radar")}


def test_prompt_and_pictures_are_those_of_the_pipeline(dataset, monkeypatch, cfg) -> None:
    """The adapter must be trained on exactly what the pipeline shows later."""
    row = build(dataset / "out", monkeypatch)["bench_fusion"][0]
    wanted = {"train": 0, "val": 0, "bench": 4}
    pairs = fusion.choose_pairs(dataset / "hub/sample.parquet", dataset / "hub/children.parquet", wanted, fusion.random.Random(1))
    pair = next(p for p in pairs if p.patch_id in row["images"][0])
    seen = {}

    class FakeVLM:
        def set_task(self, task):
            return task

        def ask(self, images, prompt):
            seen.update(images=images, prompt=prompt)
            return '{"answer": "yes"}'

    class FakeLLM:
        def generate(self, system, user):
            return ""

    question = fusion.re.search(r"^Question: (.*)$", row["prompt"], fusion.re.M)[1]
    Pipeline(cfg, FakeVLM(), FakeLLM()).answer(question, list(fusion.read_scenes(pair))[::-1], "fusion")
    assert seen["prompt"] == row["prompt"]
    for shown, path in zip(seen["images"], row["images"]):
        assert np.array_equal(np.asarray(shown), np.asarray(Image.open(dataset / "out" / path)))


def test_evaluation_and_comparison(dataset, monkeypatch, tmp_path, capsys) -> None:
    files = build(dataset / "out", monkeypatch)

    class FakeVLM:
        adapter = None

        def set_task(self, name):
            self.adapter = name
            return name

        def ask(self, images, prompt):
            return '{"answer": "%s"}' % ("arable land" if "Which one" in prompt else "yes" if self.adapter else "no")

    argv = ["x"]
    for form, task in (("fusion", "fusion"), ("optical", "vqa"), ("radar", "vqa"), ("wrong_radar", "fusion")):
        result = evaluate(FakeVLM(), files[f"bench_{form}"], dataset / "out", {"base": None, "adapter": task}, task)
        assert result["summary"]["adapter"]["accuracy"] == 1
        (tmp_path / f"{form}.json").write_text(json.dumps(result), encoding="utf-8")
        argv += [f"--{form.replace('_', '-')}", str(tmp_path / f"{form}.json")]
    monkeypatch.setattr(sys, "argv", argv)
    compare_fusion.main()
    assert "fusion adapter, wrong radar" in capsys.readouterr().out


def test_difference_is_in_points() -> None:
    a, b = np.array([1.0, 1, 1, 0] * 50), np.array([1.0, 0, 1, 0] * 50)
    gap, low, high = compare_fusion.difference(a, b)
    assert gap == 25 and 10 < low < 25 < high < 40
