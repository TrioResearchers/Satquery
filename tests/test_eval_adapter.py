"""eval_adapter.py with a fake model: no GPU and no downloads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from eval_adapter import evaluate, match, read_rows


class FakeVLM:
    """The base model answers nothing; the adapter answers a fixed box."""

    def __init__(self, box: list[int]) -> None:
        self.box, self.task = box, None

    def set_task(self, task: str | None) -> str | None:
        self.task = task
        return task

    def ask(self, images: list[Image.Image], prompt: str) -> str:
        if self.task is None:
            return "I cannot tell."
        return json.dumps({"objects": [{"label": "ship", "bbox_2d": self.box}]})


def write_rows(tmp_path: Path) -> Path:
    (tmp_path / "images").mkdir()
    rows = []
    for name, objects in (
        ("dior_a.jpg", [{"label": "ship", "bbox_2d": [100, 100, 300, 300]}]),
        ("ben_b.jpg", []),
    ):
        Image.new("RGB", (200, 100)).save(tmp_path / "images" / name)
        rows.append({"images": [f"images/{name}"], "task": "grounding", "prompt": "p", "target": {"objects": objects}})
    rows.append({"images": ["images/dior_a.jpg"], "task": "vqa", "prompt": "p", "target": {"answer": "x"}})
    path = tmp_path / "val.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_base_and_adapter_columns(tmp_path: Path) -> None:
    path = write_rows(tmp_path)
    rows = read_rows(path, "grounding", None)
    assert len(rows) == 2
    result = evaluate(FakeVLM([110, 100, 300, 300]), rows, tmp_path, {"base": None, "adapter": "grounding"})
    base, adapter = result["summary"]["base"], result["summary"]["adapter"]
    assert base["parse_rate"] == 0.0 and base["acc@0.5"] == 0.0
    assert base["negative_accuracy"] == 0.0  # unparsed text is not a correct "nothing found"
    assert adapter["acc@0.5"] == 1.0 and adapter["recall@0.5"] == 1.0 and adapter["precision@0.5"] == 1.0
    assert adapter["mean_best_iou"] == pytest.approx(0.95)
    assert adapter["negative_accuracy"] == 0.0  # it found a ship where there is none
    assert set(result["by_source"]["adapter"]) == {"dior", "ben"}


def test_match_is_one_to_one() -> None:
    truth = [[0, 0, 10, 10]]
    assert match([[0, 0, 10, 10], [0, 0, 10, 10]], truth) == 1
    assert match([[0, 0, 10, 10]], [[0, 0, 10, 10], [50, 50, 60, 60]]) == 1
    assert match([[20, 20, 30, 30]], truth) == 0
