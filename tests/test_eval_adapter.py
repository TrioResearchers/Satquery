"""eval_adapter.py with a fake model: no GPU and no downloads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from eval_adapter import answer_type, evaluate, load_images, match, normalise_answer, print_vqa_table, read_rows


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


class FakeVqaVLM:
    """The base model always says yes; the adapter gives the answers it was made with, by question."""

    def __init__(self, answers: dict[str, str]) -> None:
        self.answers, self.task, self.image_sizes = answers, None, []

    def set_task(self, task: str | None) -> str | None:
        self.task = task
        return task

    def ask(self, images: list[Image.Image], prompt: str) -> str:
        self.image_sizes.append([image.size for image in images])
        if self.task is None:
            return '{"answer": "yes"}'
        return self.answers[prompt.splitlines()[1].removeprefix("Question: ")]


def vqa_rows(tmp_path: Path, cases: list[tuple[str, str, str]]) -> list[dict]:
    """cases: (image name, question, target answer)"""
    for name, _, _ in cases:
        Image.new("RGB", (20, 10)).save(tmp_path / name)
    return [
        {"images": [name], "task": "vqa", "prompt": f"Image: x.\nQuestion: {q}\nAnswer with JSON.", "target": {"answer": a}}
        for name, q, a in cases
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Yes", "yes"), ("  Marine   waters. ", "marine waters"), ("no!", "no"), ("10 to 30%", "10 to 30%"), ("U.S.", "u.s")],
)
def test_normalise_answer(text: str, expected: str) -> None:
    assert normalise_answer(text) == expected


@pytest.mark.parametrize(
    ("target", "expected"),
    [("Yes.", "yes"), ("no", "no"), ("3", "number"), ("Two", "number"), ("0 to 144000 sqm", "number"),
     ("one bottom, one top", "text"), ("north", "text"), ("", "text")],
)
def test_answer_type(target: str, expected: str) -> None:
    assert answer_type(target) == expected


def test_vqa_accuracy_per_dataset_and_answer_type(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = vqa_rows(tmp_path, [
        ("vrsbench_a.jpg", "q1", "Yes"),
        ("vrsbench_b.jpg", "q2", "yes"),
        ("vrsbench_c.jpg", "q3", "No"),
        ("ben_d.jpg", "q4", "2"),
        ("ben_e.jpg", "q5", "Marine waters"),
    ])
    vlm = FakeVqaVLM({
        "q1": '{"answer": " YES. "}',
        "q2": "yes",  # not JSON, so it cannot be read and is wrong
        "q3": '{"answer": false}',
        "q4": '{"answer": 2}',
        "q5": '{"answer": "arable land"}',
    })
    result = evaluate(vlm, rows, tmp_path, {"base": None, "adapter": "vqa"}, "vqa")
    base, adapter = (result["summary"][name]["by_answer_type"] for name in ("base", "adapter"))
    # Always "yes" is right on 2 of 3 yes/no rows, and the separate groups show why.
    assert base["yes/no"] == {"rows": 3, "accuracy": pytest.approx(2 / 3)}
    assert base["yes"]["accuracy"] == 1.0 and base["no"]["accuracy"] == 0.0
    assert adapter["all"] == {"rows": 5, "accuracy": pytest.approx(3 / 5)}
    assert adapter["yes"]["accuracy"] == 0.5 and adapter["no"]["accuracy"] == 1.0
    assert adapter["number"]["accuracy"] == 1.0 and adapter["text"]["accuracy"] == 0.0
    assert result["summary"]["adapter"]["parse_rate"] == pytest.approx(4 / 5)
    by_source = result["by_source"]["adapter"]
    assert by_source["vrsbench"]["accuracy"] == pytest.approx(2 / 3) and by_source["ben"]["accuracy"] == 0.5
    assert by_source["ben"]["by_answer_type"]["yes"] == {"rows": 0, "accuracy": None}
    wrong = result["records"]["adapter"][4]
    assert (wrong["question"], wrong["target"], wrong["answer"], wrong["correct"]) == ("q5", "Marine waters", "arable land", False)

    print_vqa_table(result)
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["all", "all", "5", "0.400", "0.600"] in lines
    assert ["ben", "yes", "0", "n/a", "n/a"] in lines


def test_model_sees_all_images_of_a_row(tmp_path: Path) -> None:
    Image.new("L", (20, 10)).save(tmp_path / "before.png")
    Image.new("RGB", (30, 10)).save(tmp_path / "after.png")
    row = {"images": ["before.png", "after.png"], "task": "vqa", "prompt": "a\nQuestion: q", "target": {"answer": "yes"}}
    vlm = FakeVqaVLM({"q": '{"answer": "yes"}'})
    evaluate(vlm, [row], tmp_path, {"base": None, "adapter": "vqa"}, "vqa")
    assert vlm.image_sizes == [[(20, 10), (30, 10)]] * 2
    assert [image.mode for image in load_images(row, tmp_path)] == ["RGB", "RGB"]
