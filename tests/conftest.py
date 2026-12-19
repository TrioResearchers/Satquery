"""Synthetic scenes shared by the tests. No GPU and no downloads."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from affine import Affine
from rasterio.crs import CRS

from satquery.config import load_config
from satquery.io import Scene, make_scene

UTM = CRS.from_epsg(32645)
GRID = Affine(10, 0, 500_000, 0, -10, 2_500_000)  # 10 m pixels, north up


@pytest.fixture
def cfg() -> dict[str, Any]:
    """The real config.yaml, with no text LLM."""
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    config["llm"]["backend"] = "null"
    return config


def speckled_db(mean_db: np.ndarray, rng: np.random.Generator, looks: float = 4.4) -> np.ndarray:
    """Multiply linear power by gamma speckle with mean 1, and return dB."""
    return mean_db + 10 * np.log10(rng.gamma(looks, 1 / looks, mean_db.shape))


def sar_scene(water: np.ndarray, seed: int, date: dt.date | None = None) -> Scene:
    """Land at VV -10 dB and water at VV -20 dB; VH is 7 dB lower. Water is where `water` is True."""
    rng = np.random.default_rng(seed)
    vv = np.where(water, -20.0, -10.0)
    data = np.stack([speckled_db(vv, rng), speckled_db(vv - 7, rng)])
    return make_scene(data, ("VV", "VH"), "dB", "sentinel1", date=date, crs=UTM, transform=GRID, source=f"sar{seed}")


def optical_scene(size: int = 200, date: dt.date | None = None) -> Scene:
    """Vegetation everywhere, with water in the left quarter."""
    water = np.zeros((size, size), bool)
    water[:, : size // 4] = True
    reflectance = {"B2": (0.04, 0.06), "B3": (0.06, 0.08), "B4": (0.04, 0.04), "B8": (0.40, 0.02)}
    data = np.stack([np.where(water, wet, dry) for dry, wet in reflectance.values()])
    return make_scene(
        data, tuple(reflectance), "reflectance", "sentinel2", date=date, crs=UTM, transform=GRID, source="optical"
    )


@pytest.fixture
def flood_pair() -> tuple[Scene, Scene, np.ndarray]:
    """Before and after scenes, and the mask of land that stayed dry.

    Before: a river covers 5% of the image. After: the right 40% is flooded as well.
    """
    before = np.zeros((200, 200), bool)
    before[:, :10] = True
    after = before.copy()
    after[:, 120:] = True
    return (
        sar_scene(before, 1, dt.date(2020, 8, 1)),
        sar_scene(after, 2, dt.date(2020, 8, 13)),
        ~after,
    )
