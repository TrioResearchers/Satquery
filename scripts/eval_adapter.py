"""Score a trained task adapter against the base model on held-out rows of one task: grounding, vqa, change_vqa or fusion.

    uv run python scripts/eval_adapter.py --rows data/val.jsonl --adapters adapters --output eval_grounding.json
    uv run python scripts/eval_adapter.py --task vqa --rows data/val.jsonl --adapters adapters --output eval_vqa.json
    uv run python scripts/eval_adapter.py --task change_vqa --rows data/test.jsonl --adapters adapters --output eval_change_vqa.json

`--rows` is a JSONL file in the training format (README "Training data"), normally `val.jsonl` from
`prepare_data.py`. Its photos are never in `train.jsonl` (split by photo), so the scores are held out.
The SAME loaded model answers every row twice, once with the adapter switched off and once with it on,
with the exact prompt of the row and greedy decoding. Only the adapter differs between the two columns.

The scores are for our own split; they are not official results of the datasets.

Boxes are compared on the 0-1000 scale of the shown image, as in the targets.

Grounding metrics per setting:
- parse_rate / valid_json_rate: answers that could be read / were correct JSON without repair.
- acc@0.5 (positive rows): the FIRST predicted box has IoU >= 0.5 with some target box
  (as in compare_backbones.py, where an expression names one object).
- mean_best_iou (positive rows): IoU of the first predicted box with its best target, 0 if none.
- recall@0.5 / precision@0.5 (positive rows): greedy one-to-one matching of all boxes.
- negative_accuracy (rows whose target is {"objects": []}): the model also returns no object.

VQA and fusion metrics per setting:
- parse_rate: answers that could be read. An answer that could not be read counts as wrong.
- accuracy: the answer equals the target after lowercasing and removing extra spaces and final punctuation.
  Nothing else is forgiven: "two" is not "2".
- The accuracy is also given per type of the TARGET answer: yes/no, number (counts, and ranges such as
  "10 to 30%") and text. "yes" and "no" are also apart, because a model that always says "yes" looks good
  where most answers are "yes".

Change VQA metrics per setting, for all rows and per kind (normal, swapped, no_change; see prepare_change_data.py):
- parse_rate: answers that could be read. An answer that could not be read counts as wrong everywhere.
- changed_acc: "changed" is the same as in the target.
- answer_acc: the text answer equals the target, compared as for VQA. The base model does not know the wording of our
  targets, so this is mainly for comparing adapters.
- recall@0.5 / precision@0.5: one-to-one matching of all boxes, as for grounding. Precision is n/a without a predicted box.
- area_iou: overlap of the area covered by all predicted boxes and by all target boxes, average over the rows with a
  change. It gives credit for the right place when small boxes just miss IoU 0.5.

Rows are also broken down by source (dior_, vrsbench_, ben_, levir_ file-name prefixes).
"""

from __future__ import annotations

import argparse
import gc
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from satquery.config import load_config
from satquery.io import read_plain_image
from satquery.tasks import box_iou, parse

Box = Sequence[float]

ANSWER_GROUPS = ("all", "yes/no", "yes", "no", "number", "text")  # "yes/no" is "yes" and "no" together
CHANGE_KINDS = ("normal", "swapped", "no_change")
CHANGE_METRICS = ("parse_rate", "changed_acc", "answer_acc", "recall@0.5", "precision@0.5", "area_iou")
_NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


class Asker(Protocol):
    def set_task(self, task: str | None) -> str | None: ...
    def ask(self, images: list[Image.Image], prompt: str) -> str: ...


def read_rows(path: Path, task: str, limit: int | None) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("task") == task:
                rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no {task} rows")
    return rows[:limit]


def source_of(row: dict[str, Any]) -> str:
    name = Path(row["images"][0]).name
    return name.split("_", 1)[0] if "_" in name else "other"


def match(pred: list[Box], truth: list[Box], threshold: float = 0.5) -> int:
    """Number of one-to-one matches with IoU >= threshold, greedy by IoU."""
    pairs = sorted(((box_iou(p, t), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)), reverse=True)
    used_p, used_t, hits = set(), set(), 0
    for iou, i, j in pairs:
        if iou < threshold:
            break
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            hits += 1
    return hits


def normalise_answer(text: str) -> str:
    """Lowercase, single spaces, and no punctuation at the end."""
    return " ".join(text.lower().split()).rstrip(" .,;:!?")


def answer_type(target: str) -> str:
    answer = normalise_answer(target)
    if answer in ("yes", "no"):
        return answer
    return "number" if re.match(r"[-+]?\d", answer) or answer in _NUMBER_WORDS else "text"


def question_of(row: dict[str, Any]) -> str:
    question = re.search(r"^Question: (.*)$", row["prompt"], re.MULTILINE)
    return question[1] if question else row["prompt"]


def score_vqa_row(row: dict[str, Any], raw: str, root: Path) -> dict[str, Any]:
    result = parse("vqa", raw, read_plain_image(root / row["images"][0]))
    target = str(row["target"]["answer"])
    return {
        "images": row["images"],
        "source": source_of(row),
        "question": question_of(row),
        "target": target,
        "answer": result.answer,
        "correct": result.answer is not None and normalise_answer(result.answer) == normalise_answer(target),
        "answer_type": answer_type(target),
        "raw": raw,
        "parse_method": result.parse_method,
    }


def summarise_vqa(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {}
    for group in ANSWER_GROUPS:
        types = {"all": ("yes", "no", "number", "text"), "yes/no": ("yes", "no")}.get(group, (group,))
        correct = [r["correct"] for r in records if r["answer_type"] in types]
        groups[group] = {"rows": len(correct), "accuracy": sum(correct) / len(correct) if correct else None}
    return {
        "rows": len(records),
        "parse_rate": sum(r["parse_method"] != "none" for r in records) / len(records) if records else None,
        "accuracy": groups["all"]["accuracy"],
        "by_answer_type": groups,
    }


def score_grounding_row(row: dict[str, Any], raw: str, root: Path) -> dict[str, Any]:
    scene = read_plain_image(root / row["images"][0])
    result = parse("grounding", raw, scene)
    pred = [list(o.box_1000) for o in result.objects if o.kind == "box"]
    truth = [list(o["bbox_2d"]) for o in row["target"]["objects"]]
    record: dict[str, Any] = {
        "image": row["images"][0],
        "source": source_of(row),
        "raw": raw,
        "parse_method": result.parse_method,
        "n_pred": len(result.objects),
        "positive": bool(truth),
    }
    if truth:
        best = max((box_iou(pred[0], t) for t in truth), default=0.0) if pred else 0.0
        record.update(first_iou=best, hits=match(pred, truth), n_truth=len(truth), n_pred_boxes=len(pred))
    else:
        record["negative_correct"] = len(result.objects) == 0 and result.parsed
    return record


def summarise_grounding(records: list[dict[str, Any]]) -> dict[str, Any]:
    pos = [r for r in records if r["positive"]]
    neg = [r for r in records if not r["positive"]]

    def rate(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    n_truth = sum(r["n_truth"] for r in pos)
    n_pred = sum(r["n_pred_boxes"] for r in pos)
    hits = sum(r["hits"] for r in pos)
    return {
        "rows": len(records),
        "positive_rows": len(pos),
        "negative_rows": len(neg),
        "parse_rate": rate([r["parse_method"] != "none" for r in records]),
        "valid_json_rate": rate([r["parse_method"] == "json" for r in records]),
        "acc@0.5": rate([r["first_iou"] >= 0.5 for r in pos]),
        "mean_best_iou": rate([r["first_iou"] for r in pos]),
        "recall@0.5": hits / n_truth if n_truth else None,
        "precision@0.5": hits / n_pred if n_pred else None,
        "negative_accuracy": rate([r["negative_correct"] for r in neg]),
    }


def area_iou(pred: list[Box], truth: list[Box]) -> float:
    """IoU of the areas that the two lists of boxes cover, on the 0-1000 scale."""
    covered = np.zeros((2, 1000, 1000), dtype=bool)
    for layer, boxes in zip(covered, (pred, truth)):
        for x0, y0, x1, y1 in boxes:
            layer[y0:y1, x0:x1] = True
    union = (covered[0] | covered[1]).sum()
    return float((covered[0] & covered[1]).sum() / union) if union else 0.0


def score_change_row(row: dict[str, Any], raw: str, root: Path) -> dict[str, Any]:
    result = parse("change_vqa", raw, read_plain_image(root / row["images"][1]))
    target = row["target"]
    pred = [list(r.box_1000) for r in result.regions if r.kind == "box"]
    truth = target["regions"]
    return {
        "images": row["images"],
        "source": source_of(row),
        "kind": row["kind"],
        "question": question_of(row),
        "target": target,
        "changed": result.changed,
        "answer": result.answer,
        "changed_correct": result.changed is not None and result.changed == target["changed"],
        "answer_correct": result.answer is not None and normalise_answer(result.answer) == normalise_answer(target["answer"]),
        "hits": match(pred, truth),
        "n_truth": len(truth),
        "n_pred": len(pred),
        "area_iou": area_iou(pred, truth) if truth else None,
        "raw": raw,
        "parse_method": result.parse_method,
    }


def summarise_change(records: list[dict[str, Any]]) -> dict[str, Any]:
    def measure(part: list[dict[str, Any]]) -> dict[str, Any]:
        def rate(values: list[float]) -> float | None:
            return sum(values) / len(values) if values else None

        hits, n_truth, n_pred = (sum(r[key] for r in part) for key in ("hits", "n_truth", "n_pred"))
        return {
            "rows": len(part),
            "parse_rate": rate([r["parse_method"] != "none" for r in part]),
            "changed_acc": rate([r["changed_correct"] for r in part]),
            "answer_acc": rate([r["answer_correct"] for r in part]),
            "recall@0.5": hits / n_truth if n_truth else None,
            "precision@0.5": hits / n_pred if n_pred else None,
            "area_iou": rate([r["area_iou"] for r in part if r["area_iou"] is not None]),
            "rows_with_boxes": sum(r["n_pred"] > 0 for r in part),
        }

    return {**measure(records), "by_kind": {kind: measure([r for r in records if r["kind"] == kind]) for kind in CHANGE_KINDS}}


# task -> (score one answer, summarise the scored answers)
SCORERS = {
    "grounding": (score_grounding_row, summarise_grounding),
    "vqa": (score_vqa_row, summarise_vqa),
    "change_vqa": (score_change_row, summarise_change),
    "fusion": (score_vqa_row, summarise_vqa),  # only the answer is scored; the data has no true `views_used`
}


def load_images(row: dict[str, Any], root: Path) -> list[Image.Image]:
    """All images of the row, in order: change_vqa and fusion have two."""
    images = []
    for path in row["images"]:
        with Image.open(root / path) as image:
            images.append(image.convert("RGB"))
    return images


def evaluate(
    vlm: Asker, rows: list[dict[str, Any]], root: Path, settings: dict[str, str | None], task: str = "grounding"
) -> dict[str, Any]:
    """settings: column name -> adapter name (None = base model)."""
    score_row, summarise = SCORERS[task]
    records: dict[str, list[dict[str, Any]]] = {name: [] for name in settings}
    for number, row in enumerate(rows, start=1):
        images = load_images(row, root)
        for name, adapter in settings.items():
            used = vlm.set_task(adapter)
            if used != adapter:
                raise RuntimeError(f"asked for adapter {adapter!r} but the model uses {used!r}")
            records[name].append(score_row(row, vlm.ask(images, row["prompt"]), root))
        if number % 25 == 0:
            print(f"{number}/{len(rows)} rows", flush=True)
    summary = {name: summarise(recs) for name, recs in records.items()}
    by_source = {
        name: {src: summarise([r for r in recs if r["source"] == src]) for src in sorted({r["source"] for r in recs})}
        for name, recs in records.items()
    }
    return {"summary": summary, "by_source": by_source, "records": records}


def print_table(summary: dict[str, dict[str, Any]]) -> None:
    metrics = [m for m in next(iter(summary.values())) if m not in ("rows",)]
    print(f"{'setting':10}" + "".join(f"{m:>18}" for m in metrics))
    for name, values in summary.items():
        cells = []
        for m in metrics:
            v = values[m]
            cells.append(f"{'n/a':>18}" if v is None else f"{v:>18}" if isinstance(v, int) else f"{v:>18.3f}")
        print(f"{name:10}" + "".join(cells))


def print_vqa_table(result: dict[str, Any]) -> None:
    """One line per dataset and answer type, one accuracy column per setting."""
    names = list(result["summary"])
    print(f"{'dataset':10}{'answers':10}{'rows':>6}" + "".join(f"{n:>10}" for n in names))

    def cell(value: float | None) -> str:
        return f"{'n/a' if value is None else format(value, '.3f'):>10}"

    for dataset in ("all", *result["by_source"][names[0]]):
        parts = [result["summary"][n] if dataset == "all" else result["by_source"][n][dataset] for n in names]
        for group in ANSWER_GROUPS:
            cells = [part["by_answer_type"][group] for part in parts]
            print(f"{dataset:10}{group:10}{cells[0]['rows']:>6}" + "".join(cell(c["accuracy"]) for c in cells))
        print(f"{dataset:10}{'(parsed)':10}{parts[0]['rows']:>6}" + "".join(cell(p["parse_rate"]) for p in parts))


def print_change_table(summary: dict[str, dict[str, Any]]) -> None:
    """One line per kind of row and setting."""
    print(f"{'kind':11}{'setting':10}{'rows':>6}" + "".join(f"{m:>15}" for m in CHANGE_METRICS))
    for kind in ("all", *CHANGE_KINDS):
        for name, values in summary.items():
            part = values if kind == "all" else values["by_kind"][kind]
            cells = ["n/a" if part[m] is None else f"{part[m]:.3f}" for m in CHANGE_METRICS]
            print(f"{kind:11}{name:10}{part['rows']:>6}" + "".join(f"{c:>15}" for c in cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", required=True, type=Path, help="val.jsonl in the training format")
    parser.add_argument("--adapters", required=True, type=Path, help="folder with <task>/adapter_config.json")
    parser.add_argument("--task", default="grounding", choices=tuple(SCORERS))
    parser.add_argument("--limit", type=int, help="use only the first N rows of the task")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", type=Path, help="write summaries and every raw answer to this JSON file")
    args = parser.parse_args()

    import torch

    from satquery.vlm import VLM

    cfg = load_config(args.config)
    rows = read_rows(args.rows, args.task, args.limit)
    vlm = VLM(cfg)
    vlm.load_adapters(args.adapters)
    if args.task not in vlm.adapters:
        raise SystemExit(f"no {args.task} adapter in {args.adapters}")
    result = evaluate(vlm, rows, args.rows.parent, {"base": None, "adapter": args.task}, args.task)
    result["meta"] = {"task": args.task, "rows_file": str(args.rows), "adapters": str(args.adapters), "backbone": vlm.model_id,
                      "dtype": str(vlm.dtype), "device": cfg["vlm"]["device"]}
    if args.task in ("vqa", "fusion"):
        print_vqa_table(result)
    elif args.task == "change_vqa":
        print_change_table(result["summary"])
    else:
        print_table(result["summary"])
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    del vlm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
