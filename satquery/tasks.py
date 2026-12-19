"""The four tasks: what the VLM is asked, and how its text becomes a typed result.

Parsers never raise on model output. Text they cannot use gives a result with
`parse_method == "none"`, and `raw` always keeps the full text.

Both backbones write boxes as `bbox_2d: [xmin, ymin, xmax, ymax]` and points as `point_2d: [x, y]`,
integers on a 0-1000 scale (https://docs.liquid.ai/lfm/key-concepts/vision-capabilities).
The prompts ask for that format, and the parsers convert it to pixels and map coordinates.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

from satquery import TASKS
from satquery.io import BoxF, Scene, Window, box_1000_to_px, box_px_to_geo
from satquery.render import LEGENDS, Rendering

# --- Results -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    """One claimed place. A point is stored as a box with zero size and kind "point"."""

    label: str
    box_1000: tuple[int, int, int, int]  # on the chip that was shown to the VLM
    box_px: BoxF  # in the full scene
    box_geo: BoxF | None  # (xmin, ymin, xmax, ymax) in the scene CRS, None without a CRS
    kind: str = "box"
    measurements: dict[str, Any] | None = None  # filled by satquery.verify
    status: str | None = None  # filled by satquery.verify


@dataclass(frozen=True)
class TaskResult:
    raw: str
    parse_method: str = "none"  # "json", "regex" (recovered from broken output) or "none"
    notes: tuple[str, ...] = ()
    status: str | None = None  # filled by satquery.verify

    @property
    def parsed(self) -> bool:
        return self.parse_method != "none"


@dataclass(frozen=True)
class VqaResult(TaskResult):
    answer: str | None = None


@dataclass(frozen=True)
class GroundingResult(TaskResult):
    objects: tuple[Region, ...] = ()


@dataclass(frozen=True)
class ChangeResult(TaskResult):
    changed: bool | None = None
    answer: str | None = None
    regions: tuple[Region, ...] = ()


@dataclass(frozen=True)
class FusionResult(TaskResult):
    answer: str | None = None
    views_used: tuple[str, ...] = ()


RESULT_TYPES: dict[str, type[TaskResult]] = {
    "vqa": VqaResult,
    "grounding": GroundingResult,
    "change_vqa": ChangeResult,
    "fusion": FusionResult,
}


def result_to_dict(result: TaskResult) -> dict[str, Any]:
    return {"parsed": result.parsed, **asdict(result)}


# --- Prompts -------------------------------------------------------------------------------------------

_BOX_RULES = "Coordinates are integers from 0 to 1000, relative to the image width and height."

OUTPUT_FORMATS: dict[str, str] = {
    "vqa": 'Answer with JSON only, no other text:\n{"answer": "<short answer>"}',
    "grounding": (
        "Locate every object or area that matches the request. Answer with JSON only, no other text:\n"
        '{"objects": [{"label": "<short name>", "bbox_2d": [xmin, ymin, xmax, ymax]}]}\n'
        f'{_BOX_RULES} Use {{"objects": []}} if nothing matches.'
    ),
    "change_vqa": (
        "Compare the two images. Answer with JSON only, no other text:\n"
        '{"changed": true, "answer": "<short answer>", "regions": [[xmin, ymin, xmax, ymax]]}\n'
        'Set "changed" to true, false, or null if you cannot tell. "regions" are the changed areas in Media-2; '
        f"use [] if there are none. {_BOX_RULES}"
    ),
    "fusion": (
        "Both images show the same place on the same date. Use what each one shows best. "
        "Answer with JSON only, no other text:\n"
        '{"answer": "<short answer>", "views_used": ["sar", "optical"]}\n'
        'List in "views_used" only the images that support your answer.'
    ),
}


def describe_view(rendering: Rendering, role: str = "") -> str:
    """One line about a picture: its role, date and colour legend."""
    date = f", {rendering.scene.date.isoformat()}" if rendering.scene.date else ""
    return f"{role + ': ' if role else ''}{LEGENDS[rendering.settings.view]}{date}."


def build_prompt(task: str, query: str, views: Sequence[str]) -> str:
    """The text that follows the images. Use the same function to write training prompts.

    `views` has one `describe_view` line per image. Several images are called Media-1, Media-2, ...;
    `satquery.vlm.build_messages` puts the same labels in front of the images.
    """
    if len(views) == 1:
        lines = [f"Image: {views[0]}"]
    else:
        lines = [f"Media-{i}: {view}" for i, view in enumerate(views, start=1)]
    request = "Request" if task == "grounding" else "Question"
    return "\n".join([*lines, f"{request}: {query.strip()}", OUTPUT_FORMATS[task]])


# --- Reading model output --------------------------------------------------------------------------------

_NUMBER = r"\s*(-?\d+(?:\.\d+)?)\s*"
_BOX_RE = re.compile(rf"\[{_NUMBER},{_NUMBER},{_NUMBER},{_NUMBER}\]")
_POINT_RE = re.compile(rf"point_2d[\"']?\s*:\s*\[{_NUMBER},{_NUMBER}\]")
_BOX_KEYS = ("bbox_2d", "bbox", "box_2d", "box", "box_1000")


def strip_think(text: str) -> str:
    """Remove reasoning. An unclosed <think> means the output was cut off, so nothing after it is an answer."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return text.split("<think>", 1)[0].strip()


def find_json(text: str) -> tuple[list[Any], bool]:
    """All outermost JSON objects and arrays in the text, and whether every bracket could be decoded."""
    decoder, values, clean, position = json.JSONDecoder(), [], True, 0
    while match := re.compile(r"[\[{]").search(text, position):
        try:
            value, position = decoder.raw_decode(text, match.start())
            values.append(value)
        except ValueError:
            clean, position = False, match.start() + 1
        except RecursionError:  # thousands of open brackets: a degenerate output with nothing to find
            return values, False
    return values, clean


class _RegionReader:
    """Turns model coordinates into regions of the scene and remembers what it had to drop."""

    def __init__(self, scene: Scene, window: Window, default_label: str) -> None:
        self.scene, self.window, self.default_label = scene, window, default_label
        self.dropped: list[str] = []

    def region(self, coords: Any, label: Any = None, kind: str = "box") -> Region | None:
        size = 4 if kind == "box" else 2
        numeric = isinstance(coords, (list, tuple)) and len(coords) == size and all(
            isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) and 0 <= c <= 1000
            for c in coords
        )
        if numeric:
            x0, y0, x1, y1 = coords if kind == "box" else (*coords, *coords)
            if kind == "point" or (x0 < x1 and y0 < y1):
                px = box_1000_to_px((x0, y0, x1, y1), self.window)
                geo = box_px_to_geo(px, self.scene.transform) if self.scene.crs else None
                name = label.strip() if isinstance(label, str) and label.strip() else self.default_label
                return Region(name, (round(x0), round(y0), round(x1), round(y1)), px, geo, kind)
        self.dropped.append(str(coords)[:80])
        return None

    def from_item(self, item: Any) -> Region | None:
        """Read {"label", "bbox_2d"}, {"point_2d"} or a bare [x0, y0, x1, y1]."""
        if isinstance(item, list):
            return self.region(item)
        if isinstance(item, dict):
            label = item.get("label")
            for key in _BOX_KEYS:
                if key in item:
                    return self.region(item[key], label)
            if "point_2d" in item:
                return self.region(item["point_2d"], label, "point")
        self.dropped.append(str(item)[:80])
        return None

    def from_items(self, items: list[Any]) -> tuple[Region, ...]:
        return tuple(r for r in map(self.from_item, items) if r)

    def from_text(self, text: str) -> tuple[Region, ...]:
        """Last resort: boxes, then points, found anywhere in the text. Labels are lost."""
        boxes = [self.region([float(v) for v in m]) for m in _BOX_RE.findall(text)]
        points = [self.region([float(v) for v in m], kind="point") for m in _POINT_RE.findall(text)]
        return tuple(r for r in (boxes or points) if r)

    def notes(self) -> tuple[str, ...]:
        if not self.dropped:
            return ()
        return (f"dropped {len(self.dropped)} invalid boxes: {'; '.join(self.dropped[:3])}",)


def _as_text(value: Any) -> str | None:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return None if value is None else str(value).strip()


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, str):
        return {"true": True, "yes": True, "false": False, "no": False}.get(value.strip().lower())
    return value if isinstance(value, bool) else None


def _first_dict_with(values: list[Any], *keys: str) -> dict[str, Any] | None:
    return next((v for v in values if isinstance(v, dict) and any(k in v for k in keys)), None)


def _parse_grounding(raw: str, text: str, reader: _RegionReader) -> GroundingResult:
    values, clean = find_json(text)
    for value in values:
        items = value.get("objects") if isinstance(value, dict) else value
        if isinstance(items, list) and (any(isinstance(i, dict) for i in items) or (items == [] and clean)):
            objects = reader.from_items(items)
            if objects or not items:
                return GroundingResult(raw, "json", reader.notes(), objects=objects)
    reader.dropped.clear()  # the next steps read the same boxes again
    # Single objects: one {"label", "bbox_2d"}, one per line, or the complete ones of a cut-off list.
    found = reader.from_items([v for v in values if isinstance(v, dict) and ("point_2d" in v or set(_BOX_KEYS) & set(v))])
    if found:
        return GroundingResult(raw, "json" if clean else "regex", reader.notes(), objects=found)
    reader.dropped.clear()
    found = reader.from_text(text)
    return GroundingResult(raw, "regex" if found else "none", reader.notes(), objects=found)


def _parse_change(raw: str, text: str, reader: _RegionReader) -> ChangeResult:
    data = _first_dict_with(find_json(text)[0], "changed", "answer", "regions")
    if data is None:
        regions = reader.from_text(text)
        return ChangeResult(raw, "regex" if regions else "none", reader.notes(), regions=regions)
    items = data.get("regions")
    regions = reader.from_items(items if isinstance(items, list) else [])
    return ChangeResult(
        raw, "json", reader.notes(), changed=_as_bool(data.get("changed")), answer=_as_text(data.get("answer")), regions=regions
    )


def _parse_fusion(raw: str, text: str) -> FusionResult:
    data = _first_dict_with(find_json(text)[0], "answer")
    if data is None:
        return FusionResult(raw)
    views = data.get("views_used") or []
    names = [str(v).strip().lower() for v in (views if isinstance(views, list) else [views])]
    names = [{"media-1": "sar", "media-2": "optical"}.get(n, n) for n in names]  # the pipeline shows SAR first
    used = tuple(v for v in ("sar", "optical") if v in names)
    unknown = sorted(set(names) - {"sar", "optical"})
    return FusionResult(
        raw, "json", (f"ignored unknown views {unknown}",) if unknown else (), answer=_as_text(data["answer"]), views_used=used
    )


def parse(task: str, raw: str, scene: Scene, window: Window | None = None) -> TaskResult:
    """Turn raw VLM text into the typed result of `task`.

    `scene` is the full scene and `window` the part of it that the VLM saw (default: all of it).
    """
    window = window or Window(0, 0, scene.height, scene.width)
    text = strip_think(raw)
    if task == "vqa":
        data = _first_dict_with(find_json(text)[0], "answer")
        return VqaResult(raw) if data is None else VqaResult(raw, "json", answer=_as_text(data["answer"]))
    if task == "grounding":
        return _parse_grounding(raw, text, _RegionReader(scene, window, "object"))
    if task == "change_vqa":
        return _parse_change(raw, text, _RegionReader(scene, window, "changed area"))
    if task == "fusion":
        return _parse_fusion(raw, text)
    raise ValueError(f"unknown task {task!r}, use one of {TASKS}")


# --- Merging the chips of a large scene ---------------------------------------------------------------------


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


def merge_results(results: Sequence[TaskResult], windows: Sequence[Window]) -> TaskResult:
    """Combine the results of all chips into one result in full-scene coordinates.

    Regions are collected, and near-identical ones from overlapping chips (same label, IoU >= 0.5)
    are kept once. Different answers are joined with the position of their chip.
    """
    if len(results) == 1:
        return results[0]
    names = [f"chip row={w.row_off} col={w.col_off}" for w in windows]
    parsed = [r for r in results if r.parsed]
    notes = [f"{name}: {note}" for name, r in zip(names, results) for note in r.notes]
    if len(parsed) < len(results):
        notes.append(f"{len(results) - len(parsed)} of {len(results)} chips could not be parsed")
    methods = {r.parse_method for r in parsed}
    merged: dict[str, Any] = {
        "raw": "\n".join(f"[{name}]\n{r.raw}" for name, r in zip(names, results)),
        "parse_method": "none" if not parsed else "regex" if "regex" in methods else "json",
        "notes": tuple(notes),
    }
    first = results[0]
    if hasattr(first, "answer"):
        answers = [(n, r.answer) for n, r in zip(names, results) if r.answer]  # type: ignore[attr-defined]
        distinct = {a for _, a in answers}
        merged["answer"] = "; ".join(f"{n}: {a}" for n, a in answers) if len(distinct) > 1 else next(iter(distinct), None)
    if isinstance(first, ChangeResult):
        flags = [r.changed for r in results]  # type: ignore[attr-defined]
        merged["changed"] = True if True in flags else None if None in flags else False
        merged["regions"] = _without_duplicates([x for r in results for x in r.regions])  # type: ignore[attr-defined]
    if isinstance(first, GroundingResult):
        merged["objects"] = _without_duplicates([x for r in results for x in r.objects])  # type: ignore[attr-defined]
    if isinstance(first, FusionResult):
        used = {v for r in results for v in r.views_used}  # type: ignore[attr-defined]
        merged["views_used"] = tuple(v for v in ("sar", "optical") if v in used)
    return replace(first, **merged)


def _without_duplicates(regions: list[Region]) -> tuple[Region, ...]:
    kept: list[Region] = []
    for region in regions:
        if not any(k.label == region.label and box_iou(k.box_px, region.box_px) >= 0.5 for k in kept):
            kept.append(region)
    return tuple(kept)
