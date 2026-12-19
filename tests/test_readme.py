"""Run the examples in README.md, so that the documentation cannot drift away from the code."""

import json
import re
import shutil
from pathlib import Path

import pytest
import rasterio
from PIL import Image

import compare_backbones
from satquery import TASKS
from satquery.data import check_row, read_training_rows
from satquery.llm import NullLLM
from satquery.pipeline import Pipeline
from satquery.tasks import build_prompt
from test_pipeline import MockVLM

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
FLOOD_REPLY = '{"changed": true, "answer": "flood", "regions": [[600, 0, 1000, 1000]]}'


def example(name: str) -> str:
    """The code block that follows the comment <!-- tested: name -->."""
    return re.search(rf"<!-- tested: {name} -->\n```\w+\n(.*?)```", README, re.DOTALL)[1]


@pytest.fixture
def workdir(tmp_path, monkeypatch, flood_pair):
    """A folder with config.yaml and the two GeoTIFF files that the examples name."""
    shutil.copy(ROOT / "config.yaml", tmp_path)
    for scene, date in zip(flood_pair[:2], ("20200801", "20200813")):
        profile = dict(driver="GTiff", count=2, height=scene.height, width=scene.width, dtype="float32")
        with rasterio.open(
            tmp_path / f"S1A_{date}.tif", "w", crs=scene.crs, transform=scene.transform, **profile
        ) as dst:
            dst.write(scene.data)
            dst.descriptions = scene.bands
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_python_api_example_and_output_keys(workdir, monkeypatch, capsys):
    mock = classmethod(lambda cls, cfg: cls(cfg, MockVLM(FLOOD_REPLY), NullLLM()))
    monkeypatch.setattr(Pipeline, "from_config", mock)
    names: dict = {}
    exec(example("api"), names)
    result = names["result"]
    assert json.loads(capsys.readouterr().out)["result"]["changed"] is True

    documented = json.loads(re.search(r"## Output.*?```json\n(.*?)```", README, re.DOTALL)[1])
    assert documented.keys() == result.keys()
    assert documented["route"] == result["route"]
    for key in ("images", "render_settings"):
        assert documented[key][0].keys() == result[key][0].keys()
    assert documented["verified"].keys() == result["verified"].keys()
    region, shown = result["verified"]["regions"][0], documented["verified"]["regions"][0]
    assert shown.keys() == region.keys() and tuple(shown["box_geo"]) == region["box_geo"]
    assert shown["measurements"].keys() == region["measurements"].keys()
    assert shown["measurements"]["scenes"][0].keys() == region["measurements"]["scenes"][0].keys()


def test_training_data_example_matches_the_pipeline(workdir, cfg):
    exec(example("make-data"), {})
    (row,) = read_training_rows(workdir / "data" / "train.jsonl", "change_vqa")
    assert json.loads(row["messages"][1]["content"][0]["text"])["regions"] == [[600, 0, 1000, 1000]]

    vlm = MockVLM(FLOOD_REPLY)
    Pipeline(cfg, vlm, NullLLM()).answer("Which areas were flooded?", ["S1A_20200801.tif", "S1A_20200813.tif"])
    ((images, prompt),) = vlm.calls
    assert row["messages"][0]["content"][-1]["text"] == "\n" + prompt
    for path, shown in zip(row["images"], images):
        assert (shown == Image.open(path)).all()


def test_json_examples_are_valid(tmp_path):
    row = json.loads(example("training-row"))
    view = "Sentinel-2 optical image in true colour, 2024-05-01."
    assert row["prompt"] == build_prompt("grounding", "the ship in the harbour", [view])
    (tmp_path / "images").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "images" / "0001.png")
    assert check_row(row, tmp_path) == []

    targets = json.loads(example("targets"))
    assert tuple(targets) == TASKS
    for task, target in targets.items():
        images = ["images/0001.png"] * (2 if task in ("change_vqa", "fusion") else 1)
        assert check_row({"images": images, "task": task, "prompt": "x", "target": target}, tmp_path) == []

    (tmp_path / "samples.jsonl").write_text(example("compare"), encoding="utf-8")
    assert len(compare_backbones.read_samples(tmp_path / "samples.jsonl", None)) == 1


def test_links_and_files_named_in_the_readme_exist():
    headings = {re.sub(r"[^\w\- ]", "", h).strip().lower().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", README, re.M)}
    assert set(re.findall(r"\]\(#([\w-]+)\)", README)) <= headings
    for name in re.findall(r"`((?:satquery|scripts|tests)/[\w/]*\.py)`", README):
        assert (ROOT / name).is_file(), name
