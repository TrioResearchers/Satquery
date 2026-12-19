"""Read and check the JSONL training data of scripts/train_lora.py. README.md describes the format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from satquery import TASKS
from satquery.io import make_scene
from satquery.tasks import parse
from satquery.vlm import build_messages

IMAGE_COUNTS = {"vqa": (1, 2), "grounding": (1,), "change_vqa": (2,), "fusion": (2,)}
_DUMMY_SCENE = make_scene(np.zeros((1, 1, 1)), ("R",), "display", "rgb")


def check_row(row: Any, root: Path) -> list[str]:
    """Problems of one row; an empty list means that it is fine."""
    if not isinstance(row, dict):
        return ["not a JSON object"]
    if missing := [key for key in ("images", "task", "prompt", "target") if key not in row]:
        return [f"missing keys {missing}"]
    if row["task"] not in TASKS:
        return [f"unknown task {row['task']!r}"]
    problems = []
    counts = IMAGE_COUNTS[row["task"]]
    if not isinstance(row["images"], list) or len(row["images"]) not in counts:
        problems.append(f"{row['task']} needs a list of {' or '.join(map(str, counts))} image paths")
    else:
        problems += [f"image not found: {root / p}" for p in row["images"] if not (root / p).is_file()]
    if not isinstance(row["prompt"], str) or not row["prompt"].strip():
        problems.append("prompt must be text")
    # The parser used at inference must read the target without any repair.
    result = parse(row["task"], json.dumps(row["target"]), _DUMMY_SCENE)
    if result.parse_method != "json" or result.notes:
        problems.append(f"target is not in the output format of {row['task']}. {' '.join(result.notes)}".strip())
    return problems


def read_training_rows(path: str | Path, task: str) -> list[dict[str, Any]]:
    """Rows of one task as chat examples for TRL: {"images": [paths], "messages": [...]}.

    Rows of other tasks are checked and skipped, so one file can hold all tasks. Image paths are
    relative to the JSONL file. Bad rows raise one error that names their lines.
    """
    path = Path(path)
    examples, problems = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            problems.append(f"line {number}: not valid JSON ({error})")
            continue
        found = check_row(row, path.parent)
        problems += [f"line {number}: {p}" for p in found]
        if found or row["task"] != task:
            continue
        target = json.dumps(row["target"], ensure_ascii=False)
        messages = build_messages([None] * len(row["images"]), row["prompt"])
        messages.append({"role": "assistant", "content": [{"type": "text", "text": target}]})
        examples.append({"images": [str((path.parent / p).resolve()) for p in row["images"]], "messages": messages})
    if problems:
        raise ValueError(f"{path} has {len(problems)} problems:\n" + "\n".join(problems[:20]))
    if not examples:
        raise ValueError(f"{path} has no rows for task {task!r}")
    return examples
