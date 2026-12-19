"""Attach calibrated measurements to every claimed region.

`verify` is a pure function: it reads the scenes and returns a new result. It does not judge the
claim yet, so every status is "unchecked". The conformal gate will turn measurements into a status.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from satquery.io import BoxF, Scene
from satquery.render import channel, has_channel
from satquery.tasks import ChangeResult, GroundingResult, Region, TaskResult

UNCHECKED = "unchecked"
MEASURED = {"VV": "VV_db", "VH": "VH_db", "NDVI": "NDVI", "NDWI": "NDWI"}  # channel -> name in the output


def pixel_slices(box_px: BoxF, height: int, width: int) -> tuple[slice, slice]:
    """Rows and columns of all pixels that the box touches; at least one pixel, so points work too."""

    def span(low: float, high: float, size: int) -> slice:
        start = min(max(math.floor(low), 0), size - 1)
        return slice(start, min(max(math.ceil(high), start + 1), size))

    x0, y0, x1, y1 = box_px
    return span(y0, y1, height), span(x0, x1, width)


def _mean(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else None


def measure_scene(box_px: BoxF, scene: Scene) -> dict[str, Any]:
    """Statistics of one scene inside the box. NaN pixels are ignored; None means no valid pixel."""
    window = pixel_slices(box_px, scene.height, scene.width)
    out: dict[str, Any] = {
        "sensor": scene.sensor,
        "date": scene.date.isoformat() if scene.date else None,
        "valid_fraction": float(1 - scene.nodata_mask[window].mean()),
    }
    for name, label in MEASURED.items():
        if has_channel(scene, name):
            values = channel(scene, name)[window]
            values = values[np.isfinite(values)]
            out[f"{label}_mean"] = float(values.mean()) if values.size else None
            if name in ("VV", "VH"):
                out[f"{label}_std"] = float(values.std()) if values.size else None
    return out


def measure_region(box_px: BoxF, scenes: Sequence[Scene]) -> dict[str, Any]:
    """Measurements of every scene, and after-minus-before differences for a pair of one sensor."""
    out: dict[str, Any] = {"scenes": [measure_scene(box_px, s) for s in scenes]}
    out["measurable"] = any(
        value is not None for m in out["scenes"] for key, value in m.items() if key.endswith("_mean")
    )
    if len(scenes) == 2 and scenes[0].sensor == scenes[1].sensor:
        before, after = scenes
        window = pixel_slices(box_px, before.height, before.width)
        out["change_after_minus_before"] = {
            label: _mean(channel(after, name)[window] - channel(before, name)[window])
            for name, label in MEASURED.items()
            if has_channel(before, name) and has_channel(after, name)
        }
    return out


def verify(result: TaskResult, scene: Scene | Sequence[Scene]) -> TaskResult:
    """Return a copy of `result` with measurements for each region.

    Pass one scene, or two scenes on the same grid (before first, then after).
    """
    scenes = [scene] if isinstance(scene, Scene) else list(scene)

    def checked(regions: tuple[Region, ...]) -> tuple[Region, ...]:
        return tuple(replace(r, measurements=measure_region(r.box_px, scenes), status=UNCHECKED) for r in regions)

    if isinstance(result, GroundingResult):
        return replace(result, status=UNCHECKED, objects=checked(result.objects))
    if isinstance(result, ChangeResult):
        return replace(result, status=UNCHECKED, regions=checked(result.regions))
    return replace(result, status=UNCHECKED)
