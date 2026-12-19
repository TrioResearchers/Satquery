import json

import pytest
from PIL import Image

import compare_backbones
from satquery.data import read_training_rows


@pytest.fixture
def folder(tmp_path):
    for name in ("a.png", "b.png"):
        Image.new("RGB", (100, 50)).save(tmp_path / name)
    return tmp_path


def write_jsonl(path, rows):
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


GROUNDING = {
    "images": ["a.png"],
    "task": "grounding",
    "prompt": "Find the ship",
    "target": {"objects": [{"label": "ship", "bbox_2d": [1, 2, 3, 4]}]},
}
CHANGE = {
    "images": ["a.png", "b.png"],
    "task": "change_vqa",
    "prompt": "What changed?",
    "target": {"changed": False, "answer": "nothing", "regions": []},
}


def test_training_rows_become_chat_examples(folder):
    path = write_jsonl(folder / "train.jsonl", [GROUNDING, "", CHANGE])
    (example,) = read_training_rows(path, "change_vqa")
    assert [p.endswith(n) for p, n in zip(example["images"], ("a.png", "b.png"))] == [True, True]
    user, assistant = example["messages"]
    parts = [p.get("text") if p["type"] == "text" else "<image>" for p in user["content"]]
    assert parts == ["Media-1\n", "<image>", "\nMedia-2\n", "<image>", "\nWhat changed?"]
    assert json.loads(assistant["content"][0]["text"]) == CHANGE["target"]


@pytest.mark.parametrize(
    "change,message",
    [
        ({"images": ["missing.png"]}, "image not found"),
        ({"images": ["a.png", "b.png"]}, "needs a list of 1 image paths"),
        ({"target": {"answer": "no boxes"}}, "target is not in the output format"),
        ({"target": {"objects": [{"label": "x", "bbox_2d": [9, 9, 1, 1]}]}}, "dropped 1 invalid boxes"),
        ({"task": "segmentation"}, "unknown task"),
        ({"prompt": " "}, "prompt must be text"),
    ],
)
def test_bad_training_rows_are_reported_with_their_line(folder, change, message):
    path = write_jsonl(folder / "train.jsonl", [GROUNDING, {**GROUNDING, **change}])
    with pytest.raises(ValueError, match="line 2") as error:
        read_training_rows(path, "grounding")
    assert message in str(error.value)


def test_training_file_without_rows_for_the_task(folder):
    with pytest.raises(ValueError, match="no rows for task 'vqa'"):
        read_training_rows(write_jsonl(folder / "train.jsonl", [GROUNDING]), "vqa")
    with pytest.raises(ValueError, match="line 1: not valid JSON"):
        read_training_rows(write_jsonl(folder / "bad.jsonl", ["{oops"]), "vqa")


def test_compare_backbones_scores(folder):
    samples = [{"image": "a.png", "expression": "ship", "box": [10, 10, 50, 40]}] * 4
    path = write_jsonl(folder / "samples.jsonl", samples)
    replies = iter(
        [
            '{"objects": [{"label": "ship", "bbox_2d": [100, 200, 500, 800]}]}',  # exact
            '{"objects": [{"label": "ship", "bbox_2d": [500, 200, 900, 800]}]}',  # elsewhere
            "It is at [100, 200, 500, 800].",  # right box, no JSON
            "I see no ship.",
        ]
    )

    class Fake:
        def ask(self, images, prompt):
            assert "Request: ship" in prompt and images[0].size == (100, 50)
            return next(replies)

    read = compare_backbones.read_samples(path, limit=None)
    records = compare_backbones.run_backbone(Fake(), read, folder, "px")
    assert [r["iou"] for r in records] == pytest.approx([1, 0, 1, 0])
    summary = compare_backbones.summarise(records)
    assert summary["parse_rate"] == 0.75 and summary["valid_json_rate"] == 0.5
    assert summary["accuracy_at_iou_0.5"] == 0.5 and summary["samples"] == 4


def test_compare_backbones_rejects_bad_boxes(folder):
    path = write_jsonl(folder / "s.jsonl", [{"image": "a.png", "expression": "x", "box": [5, 5, 1, 1]}])
    with pytest.raises(ValueError, match="sample 1"):
        compare_backbones.read_samples(path, None)
