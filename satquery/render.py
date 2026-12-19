"""Turn calibrated scenes into RGB pictures for the VLM.

A view (for example `dual_pol`) is a list of channels. A channel is a band or a simple formula on
bands, such as VV-VH in dB or NDVI. A stretch maps each channel from a (low, high) range to 0-255:

- `separate`: 2-98 percentile range of each image on its own. Best contrast, but the same ground can
  change brightness between two dates when something else in the image changes.
- `joint`: one 2-98 percentile range shared by all images of a pair.
- `fixed`: ranges from the config, the same for every image.

Rendering reads the scene and never changes it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from satquery.io import Scene

Range = tuple[float, float]

VIEWS: dict[str, tuple[str, ...]] = {
    "vv_gray": ("VV",),
    "dual_pol": ("VV", "VH", "VV-VH"),
    "true_color": ("B4", "B3", "B2"),
    "nir_false_color": ("B8", "B4", "B3"),
    "swir": ("B12", "B8A", "B4"),
    "ndvi": ("NDVI",),
    "ndwi": ("NDWI",),
    "rgb": ("R", "G", "B"),
}
SAR_VIEWS = ("vv_gray", "dual_pol")
STRETCHES = ("separate", "joint", "fixed")

# One sentence per view, added to the prompt so the VLM knows how to read the colours.
LEGENDS: dict[str, str] = {
    "vv_gray": "Sentinel-1 radar image, VV backscatter in grey; smooth water is dark, buildings are bright",
    "dual_pol": "Sentinel-1 radar image, red = VV, green = VH, blue = VV minus VH in dB; smooth water is dark",
    "true_color": "Sentinel-2 optical image in true colour",
    "nir_false_color": "Sentinel-2 false-colour image, red = near infrared; vegetation is red, water is dark",
    "swir": "Sentinel-2 short-wave infrared composite; vegetation is green, water is dark, bare soil is pink or brown",
    "ndvi": "Sentinel-2 NDVI in grey; dense vegetation is bright",
    "ndwi": "Sentinel-2 NDWI in grey; open water is bright",
    "rgb": "satellite image in true colour",
}


@dataclass(frozen=True)
class RenderSettings:
    """Everything needed to reproduce a picture from its scene."""

    view: str
    channels: tuple[str, ...]
    stretch: str
    ranges: tuple[Range, ...]  # one (low, high) per channel, in calibrated units
    lee_filter: bool = False
    lee_window: int | None = None
    lee_looks: float | None = None


@dataclass(frozen=True)
class Rendering:
    """The picture, the calibrated scene it shows, and how it was made."""

    image: Image.Image
    scene: Scene
    settings: RenderSettings


# --- Channels ----------------------------------------------------------------------------------------


def _normalised_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b). Negative reflectance is set to 0 first, so the result stays in [-1, 1]."""
    a, b = np.maximum(a, 0), np.maximum(b, 0)  # NaN stays NaN
    total = a + b
    return np.divide(a - b, total, out=np.full_like(total, np.nan), where=total > 0)


FORMULAS = {
    "VV-VH": (("VV", "VH"), np.subtract),
    "NDVI": (("B8", "B4"), _normalised_difference),
    "NDWI": (("B3", "B8"), _normalised_difference),  # McFeeters: green and near infrared
}


def has_channel(scene: Scene, name: str) -> bool:
    needed = FORMULAS[name][0] if name in FORMULAS else (name,)
    return all(band in scene.bands for band in needed)


def channel(scene: Scene, name: str) -> np.ndarray:
    """A band or a formula, in calibrated units. Formulas return a new array."""
    if name in FORMULAS:
        bands, formula = FORMULAS[name]
        return formula(*(scene.band(b) for b in bands))
    return scene.band(name)


def lee_filter_db(values_db: np.ndarray, window: int, looks: float) -> np.ndarray:
    """Classic Lee speckle filter. Works in linear power, where speckle is multiplicative.

    output = mean + k * (value - mean), with k near 0 in flat areas and near 1 at strong edges.
    """
    if window % 2 == 0:
        raise ValueError("lee_window must be odd")
    power = 10 ** (values_db.astype(np.float64) / 10)
    valid = np.isfinite(power)
    filled = np.where(valid, power, 0)
    count = np.maximum(_box_sum(valid.astype(np.float64), window), 1)
    mean = _box_sum(filled, window) / count
    variance = np.maximum(_box_sum(filled**2, window) / count - mean**2, 0)
    speckle = 1 / looks  # squared variation coefficient of speckle
    signal = np.maximum(variance - speckle * mean**2, 0) / (1 + speckle)
    k = np.divide(signal, variance, out=np.zeros_like(variance), where=variance > 0)
    smooth = mean + k * (filled - mean)
    return np.where(valid, 10 * np.log10(np.maximum(smooth, 1e-10)), np.nan).astype(np.float32)


def _box_sum(values: np.ndarray, window: int) -> np.ndarray:
    """Sum over a window x window neighbourhood; outside the image counts as 0."""
    half = window // 2
    total = np.pad(values, ((half + 1, half), (half + 1, half))).cumsum(axis=0).cumsum(axis=1)
    return total[window:, window:] - total[:-window, window:] - total[window:, :-window] + total[:-window, :-window]


def _view_channels(scene: Scene, view: str, cfg: dict[str, Any]) -> list[np.ndarray]:
    missing = [name for name in VIEWS[view] if not has_channel(scene, name)]
    if missing:
        raise ValueError(f"view {view!r} needs {missing}, but {scene.source or 'the scene'} has {list(scene.bands)}")
    if not (cfg["lee_filter"] and view in SAR_VIEWS):
        return [channel(scene, name) for name in VIEWS[view]]
    smooth = {b: lee_filter_db(scene.band(b), cfg["lee_window"], cfg["lee_looks"]) for b in scene.bands}
    return [smooth["VV"] - smooth["VH"] if name == "VV-VH" else smooth[name] for name in VIEWS[view]]


# --- Stretch and picture -------------------------------------------------------------------------------


def default_view(scene: Scene, cfg: dict[str, Any]) -> str:
    """The view from the config, or `vv_gray` when a SAR scene has no VH."""
    if scene.sensor == "rgb":
        return "rgb"
    if scene.is_sar:
        return cfg["sar_view"] if has_channel(scene, "VH") else "vv_gray"
    return cfg["optical_view"]


def stretch_settings(
    scenes: Sequence[Scene], view: str, cfg: dict[str, Any], stretch: str | None = None
) -> list[RenderSettings]:
    """Choose the channel ranges for scenes that share one view. `cfg` is the `render` section.

    Call it with full scenes, then render chips with the result: every chip gets the same colours.
    """
    stretch = stretch or cfg["stretch"]
    if stretch not in STRETCHES:
        raise ValueError(f"unknown stretch {stretch!r}, use one of {STRETCHES}")
    names = VIEWS[view]
    if view == "rgb":  # already a picture
        ranges = [tuple((0.0, 255.0) for _ in names)] * len(scenes)
    elif stretch == "fixed":
        windows = tuple((float(lo), float(hi)) for lo, hi in (cfg["fixed_windows"][n] for n in names))
        ranges = [windows] * len(scenes)
    else:
        values = [[c[np.isfinite(c)] for c in _view_channels(s, view, cfg)] for s in scenes]
        groups = values if stretch == "separate" else [[np.concatenate(c) for c in zip(*values)]]
        ranges = [tuple(_percentile_range(c, cfg["percentiles"]) for c in group) for group in groups]
        if stretch == "joint":
            ranges = ranges * len(scenes)
    lee = bool(cfg["lee_filter"]) and view in SAR_VIEWS
    lee_args = {"lee_filter": lee, "lee_window": cfg["lee_window"], "lee_looks": cfg["lee_looks"]} if lee else {}
    return [RenderSettings(view, names, stretch, r, **lee_args) for r in ranges]


def _percentile_range(values: np.ndarray, percentiles: Sequence[float]) -> Range:
    if values.size == 0:
        return (0.0, 1.0)
    low, high = np.percentile(values, percentiles)
    return (float(low), float(high))


def render(scene: Scene, settings: RenderSettings) -> Rendering:
    """Draw one scene or chip. Nodata pixels are black."""
    cfg = {"lee_filter": settings.lee_filter, "lee_window": settings.lee_window, "lee_looks": settings.lee_looks}
    planes = []
    for values, (low, high) in zip(_view_channels(scene, settings.view, cfg), settings.ranges):
        scaled = (values - low) / max(high - low, 1e-6)
        planes.append(np.round(np.nan_to_num(np.clip(scaled, 0, 1), nan=0.0) * 255).astype(np.uint8))
    if len(planes) == 1:
        planes = planes * 3
    return Rendering(Image.fromarray(np.stack(planes, axis=-1)), scene, settings)


def render_scenes(
    scenes: Sequence[Scene], cfg: dict[str, Any], view: str | None = None, stretch: str | None = None
) -> list[Rendering]:
    """Render whole scenes that share one view, for example a before/after pair."""
    view = view or default_view(scenes[0], cfg)
    return [render(s, settings) for s, settings in zip(scenes, stretch_settings(scenes, view, cfg, stretch))]
