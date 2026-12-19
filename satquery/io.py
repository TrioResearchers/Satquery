"""Read satellite images into calibrated scenes, align pairs, and tile large scenes.

A `Scene` holds measurements (dB, reflectance), never display values. Its arrays are read-only, so
no later step can overwrite them. `satquery.render` makes the pictures for the VLM.

Pixel convention: a box is (x0, y0, x1, y1) in pixel edges, x to the right and y down. The top-left
pixel covers (0, 0, 1, 1), and a full image of width W and height H is (0, 0, W, H). This is the
same convention as rasterio transforms, so `transform @ (x, y)` gives map coordinates.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject

log = logging.getLogger(__name__)

PLAIN_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
TIFF_SUFFIXES = (".tif", ".tiff")
# Position of each band in the `band_id` numbering of Sentinel-2 metadata files.
S2_BAND_IDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")


@dataclass(frozen=True)
class Scene:
    """One acquisition. `data` is calibrated, read-only, and NaN where `nodata_mask` is True."""

    data: np.ndarray  # (bands, height, width), float32
    bands: tuple[str, ...]  # "VV", "VH", "B4", "R", ...
    units: str  # "dB", "reflectance" or "display" (plain RGB pictures, 0-255)
    sensor: str  # "sentinel1", "sentinel2" or "rgb"
    nodata_mask: np.ndarray  # (height, width), True where a pixel is not valid
    date: dt.date | None = None
    crs: CRS | None = None
    transform: Affine = field(default_factory=Affine.identity)
    source: str = ""
    history: tuple[str, ...] = ()  # what was done to the data, in order

    def __post_init__(self) -> None:
        if self.data.ndim != 3 or self.data.shape[0] != len(self.bands):
            raise ValueError(f"data has shape {self.data.shape} but there are {len(self.bands)} band names")
        if self.nodata_mask.shape != self.data.shape[1:]:
            raise ValueError("nodata_mask must have the same height and width as data")
        self.data.setflags(write=False)
        self.nodata_mask.setflags(write=False)

    @property
    def height(self) -> int:
        return self.data.shape[1]

    @property
    def width(self) -> int:
        return self.data.shape[2]

    @property
    def is_sar(self) -> bool:
        return self.sensor == "sentinel1"

    def band(self, name: str) -> np.ndarray:
        if name not in self.bands:
            raise KeyError(f"{self.source or 'scene'} has bands {list(self.bands)}, not {name!r}")
        return self.data[self.bands.index(name)]


def make_scene(data: np.ndarray, bands: tuple[str, ...], units: str, sensor: str, **kwargs: Any) -> Scene:
    """Build a Scene from an array, taking non-finite values in any band as nodata."""
    data = np.array(data, dtype=np.float32)  # always a copy: the Scene will make it read-only
    mask = ~np.isfinite(data).all(axis=0)
    data[:, mask] = np.nan
    return Scene(data, tuple(bands), units, sensor, mask, **kwargs)


# --- Sentinel-1 ------------------------------------------------------------------------------------


def detect_sar_units(values: np.ndarray) -> str:
    """Return "db" or "linear" for calibrated backscatter.

    dB values are mostly negative (about -30 to +5). Linear values are small positive numbers.
    Uncalibrated digital numbers are positive and large; they raise an error, because turning them
    into dB without the calibration table would give wrong measurements.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("no valid SAR pixels")
    if np.median(finite) < 0:
        return "db"
    if np.percentile(finite, 90) > 10:
        raise ValueError(
            "SAR values look like uncalibrated digital numbers. Calibrate to sigma0 or gamma0 first, "
            "or set io.sar_units to db or linear if the values are correct."
        )
    return "linear"


def linear_to_db(values: np.ndarray, floor: float) -> np.ndarray:
    return 10 * np.log10(np.maximum(values, floor))  # NaN stays NaN


# --- Sentinel-2 ------------------------------------------------------------------------------------


def normalise_band_name(name: str) -> str:
    """"B04" -> "B4", "b8a" -> "B8A", "Sigma0_VV_db" -> "VV". Unknown names are returned unchanged."""
    upper = name.strip().upper()
    if pol := re.search(r"(?<![A-Z])(VV|VH)(?![A-Z])", upper.replace("_", " ")):
        return pol.group(1)
    if s2 := re.match(r"B0?(\d{1,2}A?)(?![0-9A-Z])", upper):
        return f"B{s2.group(1)}"
    return name.strip()


def _s2_metadata_from_xml(path: Path) -> tuple[dict[str, float], float | None]:
    """Offsets per band and quantification value from an MTD_MSIL2A.xml next to the image."""
    offsets: dict[str, float] = {}
    quantification = None
    for xml in sorted(path.parent.glob("MTD_MSIL2A*.xml"))[:1]:
        for node in ET.parse(xml).getroot().iter():
            tag = node.tag.split("}")[-1]
            if tag == "BOA_ADD_OFFSET" and node.text:
                offsets[S2_BAND_IDS[int(node.attrib["band_id"])]] = float(node.text)
            elif tag == "BOA_QUANTIFICATION_VALUE" and node.text:
                quantification = float(node.text)
    return offsets, quantification


def _find_tag(tags: dict[str, str], name: str) -> float | None:
    for key, value in tags.items():
        if key.upper().endswith(name):
            return float(value)
    return None


def s2_scaling(
    path: Path, src: rasterio.DatasetReader, bands: tuple[str, ...], cfg: dict[str, Any]
) -> tuple[list[float], float, str]:
    """Offset per band, quantification value, and where the offset came from.

    Order: GeoTIFF tags of the band, then of the file, then MTD_MSIL2A.xml, then the config.
    """
    xml_offsets, xml_quantification = _s2_metadata_from_xml(path)
    file_offset = _find_tag(src.tags(), "BOA_ADD_OFFSET")
    offsets, sources = [], set()
    for index, band in enumerate(bands, start=1):
        candidates = (
            (_find_tag(src.tags(index), "BOA_ADD_OFFSET"), "file tags"),
            (file_offset, "file tags"),
            (xml_offsets.get(band), "MTD_MSIL2A.xml"),
            (float(cfg["s2_boa_offset"]), "config"),
        )
        value, source = next(c for c in candidates if c[0] is not None)
        offsets.append(value)
        sources.add(source)
    quantification = (
        _find_tag(src.tags(), "QUANTIFICATION_VALUE") or xml_quantification or float(cfg["s2_quantification"])
    )
    return offsets, quantification, " and ".join(sorted(sources))


def dn_to_reflectance(dn: np.ndarray, offsets: list[float], quantification: float) -> np.ndarray:
    """Sentinel-2 L2A: reflectance = (DN + BOA_ADD_OFFSET) / quantification, for (bands, h, w)."""
    return (dn + np.asarray(offsets, dtype=np.float32)[:, None, None]) / quantification


# --- Readers ---------------------------------------------------------------------------------------


def date_from_name(name: str) -> dt.date | None:
    """First YYYYMMDD, YYYY-MM-DD or YYYY_MM_DD in a file name. In Sentinel names it is the sensing date."""
    for match in re.finditer(r"(?<!\d)(20\d{2})([-_]?)(\d{2})\2(\d{2})(?!\d)", name):
        try:
            return dt.date(int(match[1]), int(match[3]), int(match[4]))
        except ValueError:
            continue
    return None


def _guess_sensor(bands: tuple[str, ...], path: Path, dtype: str) -> str:
    if any(b in ("VV", "VH") for b in bands):
        return "sentinel1"
    if any(b in S2_BAND_IDS for b in bands):
        return "sentinel2"
    if re.match(r"S1[A-D]_", path.name.upper()):
        return "sentinel1"
    if re.match(r"(S2[A-D]_|T\d{2}[A-Z]{3}_)", path.name.upper()):
        return "sentinel2"
    if dtype == "uint8" and len(bands) >= 3:
        return "rgb"
    raise ValueError(
        f"{path}: cannot tell the sensor. Set the band descriptions (VV, VH, B4, ...) or pass sensor=."
    )


def read_plain_image(path: str | Path, date: dt.date | None = None) -> Scene:
    """PNG or JPEG. There is nothing to calibrate, so later steps cannot measure these scenes."""
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1)
    return make_scene(
        array, ("R", "G", "B"), "display", "rgb", date=date or date_from_name(Path(path).name), source=str(path)
    )


def read_geotiff(
    path: str | Path, cfg: dict[str, Any], date: dt.date | None = None, sensor: str | None = None
) -> Scene:
    """Read a Sentinel-1, Sentinel-2 or 8-bit RGB GeoTIFF. `cfg` is the `io` section of config.yaml."""
    path = Path(path)
    with rasterio.open(path) as src:
        raw = src.read().astype(np.float32)
        valid = src.read_masks() != 0  # covers nodata values, alpha bands and mask bands
        dtype = src.dtypes[0]
        described = all(src.descriptions)
        bands = tuple(normalise_band_name(d or f"band {i}") for i, d in enumerate(src.descriptions, start=1))
        sensor = sensor or _guess_sensor(bands, path, dtype)
        history: list[str] = []
        if sensor != "rgb" and not described:
            bands = _default_band_names(cfg, sensor, src.count, path)
            history.append(f"no band descriptions, assumed {list(bands)}")
        if sensor == "sentinel2":
            offsets, quantification, offset_source = s2_scaling(path, src, bands, cfg)
        geo = {"crs": src.crs, "transform": src.transform}

    raw[~valid] = np.nan
    if not np.isfinite(raw).any():
        raise ValueError(f"{path}: no valid pixels")
    if sensor == "rgb":
        raw, bands, units = raw[:3], ("R", "G", "B"), "display"
    else:
        # Products without a nodata tag mark empty pixels with 0 in every band.
        empty = (raw == 0).all(axis=0)
        raw[:, empty] = np.nan
        if sensor == "sentinel1":
            units = "dB"
            found = detect_sar_units(raw) if cfg["sar_units"] == "auto" else cfg["sar_units"]
            if found == "linear":
                raw = linear_to_db(raw, cfg["sar_linear_floor"])
                history.append("converted linear backscatter to dB")
        else:
            units = "reflectance"
            if np.issubdtype(np.dtype(dtype), np.floating) and np.nanpercentile(raw, 99) <= 5:
                history.append("values already were reflectance")
            else:
                raw = dn_to_reflectance(raw, offsets, quantification)
                history.append(f"DN to reflectance with BOA offset {sorted(set(offsets))} from {offset_source}")
                if np.nanmean(raw < -0.02) > 0.05:
                    log.warning(
                        "%s: over 5%% of the reflectance is negative. The BOA offset was probably already "
                        "applied; set io.s2_boa_offset to 0 for this product.", path
                    )
    return make_scene(
        raw, bands, units, sensor, date=date or date_from_name(path.name), source=str(path), history=tuple(history), **geo
    )


def _default_band_names(cfg: dict[str, Any], sensor: str, count: int, path: Path) -> tuple[str, ...]:
    key = "s1_band_names" if sensor == "sentinel1" else "s2_band_names"
    names = cfg[key]
    if sensor == "sentinel1" and count == 1:  # single-polarisation file: the name says which one
        names = [next((p for p in ("VH", "VV") if re.search(rf"(?<![A-Z]){p}(?![A-Z])", path.name.upper())), "VV")]
    if not names or len(names) != count:
        raise ValueError(f"{path}: {count} bands without descriptions; set io.{key} to their {count} names")
    return tuple(names)


def read_scene(
    path: str | Path, cfg: dict[str, Any], date: dt.date | None = None, sensor: str | None = None
) -> Scene:
    """Read any supported file. `cfg` is the `io` section of config.yaml."""
    suffix = Path(path).suffix.lower()
    if suffix in PLAIN_IMAGE_SUFFIXES:
        return read_plain_image(path, date)
    if suffix in TIFF_SUFFIXES:
        return read_geotiff(path, cfg, date, sensor)
    raise ValueError(f"{path}: unsupported file type (use {PLAIN_IMAGE_SUFFIXES + TIFF_SUFFIXES})")


# --- Pairs -----------------------------------------------------------------------------------------


def same_grid(a: Scene, b: Scene) -> bool:
    """Same CRS, same shape, and transforms that agree to a hundredth of a pixel."""
    if a.crs != b.crs or (a.height, a.width) != (b.height, b.width):
        return False
    tolerance = 0.01 * max(abs(a.transform.a), abs(a.transform.b), 1e-12)
    corners = [(0, 0), (a.width, 0), (0, a.height)]
    return all(np.allclose(a.transform @ c, b.transform @ c, rtol=0, atol=tolerance) for c in corners)


def align_to(scene: Scene, reference: Scene) -> Scene:
    """Return `scene` on the pixel grid of `reference`, resampling (bilinear) only if needed.

    SAR is resampled in linear power and converted back, because averaging dB values is biased low.
    """
    if same_grid(scene, reference):
        return scene
    if scene.crs is None or reference.crs is None:
        raise ValueError(
            f"{scene.source} and {reference.source} have different grids and at least one has no CRS, "
            "so they cannot be aligned. Use georeferenced files or images of the same size."
        )
    source = 10 ** (scene.data / 10) if scene.units == "dB" else scene.data
    out = np.full((len(scene.bands), reference.height, reference.width), np.nan, dtype=np.float32)
    reproject(
        source.astype(np.float32),
        out,
        src_transform=scene.transform,
        src_crs=scene.crs,
        src_nodata=np.nan,
        dst_transform=reference.transform,
        dst_crs=reference.crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    if scene.units == "dB":
        out = linear_to_db(out, 1e-10)
    note = f"reprojected (bilinear) from {scene.crs} {scene.height}x{scene.width} to the grid of {reference.source}"
    log.info("%s: %s", scene.source, note)
    aligned = make_scene(out, scene.bands, scene.units, scene.sensor)
    return replace(
        aligned,
        date=scene.date,
        crs=reference.crs,
        transform=reference.transform,
        source=scene.source,
        history=(*scene.history, note),
    )


# --- Tiles and box coordinates -----------------------------------------------------------------------

BoxF = tuple[float, float, float, float]


@dataclass(frozen=True)
class Window:
    """A rectangle of a scene, in pixels."""

    row_off: int
    col_off: int
    height: int
    width: int


def tile_windows(height: int, width: int, size: int) -> list[Window]:
    """Cover the scene with windows of at most size x size, row by row.

    The last row and column are moved back inside the scene, so they overlap their neighbours
    instead of becoming thin strips that a VLM cannot read.
    """

    def starts(length: int) -> list[int]:
        return [0] if length <= size else [*range(0, length - size, size), length - size]

    return [
        Window(r, c, min(size, height), min(size, width)) for r in starts(height) for c in starts(width)
    ]


def crop(scene: Scene, window: Window) -> Scene:
    """Cut a window out of a scene. The transform moves with it, so map coordinates stay correct."""
    rows = slice(window.row_off, window.row_off + window.height)
    cols = slice(window.col_off, window.col_off + window.width)
    return replace(
        scene,
        data=scene.data[:, rows, cols],
        nodata_mask=scene.nodata_mask[rows, cols],
        transform=scene.transform @ Affine.translation(window.col_off, window.row_off),
    )


def box_1000_to_px(box: BoxF, window: Window) -> BoxF:
    """Box on the VLM's 0-1000 scale of one chip -> pixels of the full scene."""
    x0, y0, x1, y1 = box
    return (
        window.col_off + x0 / 1000 * window.width,
        window.row_off + y0 / 1000 * window.height,
        window.col_off + x1 / 1000 * window.width,
        window.row_off + y1 / 1000 * window.height,
    )


def box_px_to_1000(box: BoxF, window: Window) -> tuple[int, int, int, int]:
    """Pixels of the full scene -> integers on the 0-1000 scale of one chip. Use it to write targets."""
    x0, y0, x1, y1 = box
    values = (
        (x0 - window.col_off) / window.width,
        (y0 - window.row_off) / window.height,
        (x1 - window.col_off) / window.width,
        (y1 - window.row_off) / window.height,
    )
    return tuple(min(1000, max(0, round(v * 1000))) for v in values)  # type: ignore[return-value]


def box_px_to_geo(box: BoxF, transform: Affine) -> BoxF:
    """Pixels of the full scene -> (xmin, ymin, xmax, ymax) in the units of the scene's CRS."""
    x0, y0, x1, y1 = box
    corners = [transform @ p for p in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    xs, ys = zip(*corners)
    return (min(xs), min(ys), max(xs), max(ys))


def box_geo_to_px(box: BoxF, transform: Affine) -> BoxF:
    """Inverse of `box_px_to_geo` for north-up images."""
    return box_px_to_geo(box, ~transform)
