import datetime as dt
import logging

import numpy as np
import pytest
import rasterio
from affine import Affine
from PIL import Image

from conftest import GRID, UTM, sar_scene
from satquery.io import (
    align_to,
    box_1000_to_px,
    box_geo_to_px,
    box_px_to_1000,
    box_px_to_geo,
    crop,
    date_from_name,
    detect_sar_units,
    make_scene,
    normalise_band_name,
    read_scene,
    same_grid,
    tile_windows,
)


def write_tiff(path, data, descriptions=None, tags=None, crs=UTM, transform=GRID, nodata=None):
    count, height, width = data.shape
    profile = dict(driver="GTiff", count=count, height=height, width=width, dtype=data.dtype, nodata=nodata)
    with rasterio.open(path, "w", crs=crs, transform=transform, **profile) as dst:
        dst.write(data)
        if descriptions:
            dst.descriptions = descriptions
        if tags:
            dst.update_tags(**tags)
    return path


# --- Sentinel-1 ---


def test_detects_linear_and_db():
    scene = sar_scene(np.zeros((50, 50), bool), seed=0)
    assert detect_sar_units(scene.data) == "db"
    assert detect_sar_units(10 ** (scene.data / 10)) == "linear"
    with pytest.raises(ValueError, match="uncalibrated"):
        detect_sar_units(np.full((5, 5), 320.0))


def test_linear_and_db_files_give_the_same_scene(tmp_path, cfg):
    db = sar_scene(np.zeros((30, 30), bool), seed=0).data.copy()
    names = ("VV", "VH")
    a = read_scene(write_tiff(tmp_path / "S1A_20200801_db.tif", db, names), cfg["io"])
    b = read_scene(write_tiff(tmp_path / "S1A_20200801_lin.tif", 10 ** (db / 10), names), cfg["io"])
    np.testing.assert_allclose(a.data, b.data, atol=1e-3)
    assert a.units == b.units == "dB" and a.date == dt.date(2020, 8, 1)
    assert b.history == ("converted linear backscatter to dB",) and a.history == ()


def test_sentinel1_nodata_is_masked_and_zero_in_one_band_is_clipped(tmp_path, cfg):
    data = np.full((2, 6, 6), 0.1, dtype=np.float32)
    data[:, 0, 0] = 0  # empty pixel: 0 in every band
    data[1, 1, 1] = 0  # noise-corrected VH can be 0 where VV is valid
    data[0, 2, 2] = -9999  # declared nodata
    scene = read_scene(write_tiff(tmp_path / "x.tif", data, ("VV", "VH"), nodata=-9999), cfg["io"])
    assert scene.nodata_mask.sum() == 2 and scene.nodata_mask[0, 0] and scene.nodata_mask[2, 2]
    assert np.isnan(scene.data[:, 0, 0]).all()
    assert scene.band("VH")[1, 1] == pytest.approx(-50)


def test_bands_without_descriptions_use_the_config(tmp_path, cfg):
    data = np.full((2, 4, 4), -10, dtype=np.float32)
    scene = read_scene(write_tiff(tmp_path / "S1A_IW_GRDH_20200801T000000.tif", data), cfg["io"])
    assert scene.bands == ("VV", "VH") and "assumed" in scene.history[0]
    with pytest.raises(ValueError, match="cannot tell the sensor"):
        read_scene(write_tiff(tmp_path / "unknown.tif", data), cfg["io"])


# --- Sentinel-2 ---

DN = np.array([[[1500]], [[4000]]], dtype=np.uint16) * np.ones((1, 4, 4), dtype=np.uint16)


def test_sentinel2_offset_from_config_tags_and_xml(tmp_path, cfg):
    bands = ("B04", "B08")
    scene = read_scene(write_tiff(tmp_path / "a.tif", DN, bands), cfg["io"])
    assert scene.bands == ("B4", "B8") and scene.units == "reflectance"
    np.testing.assert_allclose(scene.data[:, 0, 0], [0.05, 0.30], atol=1e-6)
    assert "from config" in scene.history[0]

    tagged = read_scene(write_tiff(tmp_path / "b.tif", DN, bands, tags={"BOA_ADD_OFFSET": "0"}), cfg["io"])
    np.testing.assert_allclose(tagged.data[:, 0, 0], [0.15, 0.40], atol=1e-6)
    assert "from file tags" in tagged.history[0]

    (tmp_path / "MTD_MSIL2A.xml").write_text(
        '<n1:L2A xmlns:n1="x"><BOA_QUANTIFICATION_VALUE unit="none">10000</BOA_QUANTIFICATION_VALUE>'
        '<BOA_ADD_OFFSET band_id="3">-500</BOA_ADD_OFFSET><BOA_ADD_OFFSET band_id="7">-1000</BOA_ADD_OFFSET></n1:L2A>'
    )
    xml = read_scene(tmp_path / "a.tif", cfg["io"])
    np.testing.assert_allclose(xml.data[:, 0, 0], [0.10, 0.30], atol=1e-6)
    assert "from MTD_MSIL2A.xml" in xml.history[0]


def test_sentinel2_keeps_float_reflectance_and_warns_about_a_double_offset(tmp_path, cfg, caplog):
    reflectance = np.full((1, 4, 4), 0.2, dtype=np.float32)
    scene = read_scene(write_tiff(tmp_path / "r.tif", reflectance, ("B4",)), cfg["io"])
    np.testing.assert_allclose(scene.data, 0.2)
    with caplog.at_level(logging.WARNING):
        read_scene(write_tiff(tmp_path / "old.tif", DN[:1] - 1000, ("B4",)), cfg["io"])
    assert "already" in caplog.text


# --- Scenes, names, dates ---


def test_png_is_a_display_scene(tmp_path, cfg):
    Image.new("RGB", (8, 6), (10, 20, 30)).save(tmp_path / "city_2021-03-04.png")
    scene = read_scene(tmp_path / "city_2021-03-04.png", cfg["io"])
    assert (scene.sensor, scene.units, scene.height, scene.width) == ("rgb", "display", 6, 8)
    assert scene.date == dt.date(2021, 3, 4) and scene.crs is None


def test_calibrated_arrays_are_read_only():
    scene = sar_scene(np.zeros((4, 4), bool), seed=0)
    with pytest.raises(ValueError, match="read-only"):
        scene.data[0, 0, 0] = 1.0


def test_band_names_and_dates():
    names = {"B04": "B4", "b8a": "B8A", "Sigma0_VV_db": "VV", "B4, central wavelength 665 nm": "B4", "Band 1": "Band 1"}
    assert {n: normalise_band_name(n) for n in names} == names
    assert date_from_name("S1A_IW_GRDH_1SDV_20200829T001234_20200829T001259.tif") == dt.date(2020, 8, 29)
    assert date_from_name("flood_2020-13-40.png") is None


# --- Pairs ---


def test_align_returns_the_same_scene_when_grids_match(flood_pair):
    before, after, _ = flood_pair
    assert align_to(after, before) is after


def test_align_reprojects_and_records_it():
    flat = np.stack([np.full((100, 100), -10.0), np.full((100, 100), -17.0)])
    reference = make_scene(flat, ("VV", "VH"), "dB", "sentinel1", crs=UTM, transform=GRID, source="ref")
    shifted_grid = GRID @ Affine.translation(-20, -20) @ Affine.scale(2)  # 20 m pixels, other origin
    other = make_scene(flat, ("VV", "VH"), "dB", "sentinel1", crs=UTM, transform=shifted_grid, source="other")
    aligned = align_to(other, reference)
    assert same_grid(aligned, reference) and not same_grid(other, reference)
    np.testing.assert_allclose(aligned.data[0], -10, atol=1e-3)
    assert "reprojected (bilinear)" in aligned.history[-1]


def test_align_keeps_features_in_place():
    water = np.zeros((100, 100), bool)
    water[40:60, 20:50] = True
    data = np.where(water, -20.0, -10.0)[None]
    source = make_scene(data, ("VV",), "dB", "sentinel1", crs=UTM, transform=GRID)
    reference = crop(source, tile_windows(100, 100, 80)[-1])  # same pixels, origin moved by (20, 20)
    aligned = align_to(source, reference)
    np.testing.assert_allclose(aligned.data, reference.data, atol=1e-3)


def test_align_needs_a_crs_when_shapes_differ():
    a = make_scene(np.zeros((3, 4, 4)), ("R", "G", "B"), "display", "rgb")
    b = make_scene(np.zeros((3, 5, 4)), ("R", "G", "B"), "display", "rgb")
    with pytest.raises(ValueError, match="cannot be aligned"):
        align_to(b, a)


# --- Tiles and boxes ---


@pytest.mark.parametrize("height,width", [(512, 512), (513, 1024), (1300, 700), (300, 200)])
def test_tiles_cover_the_scene_without_thin_strips(height, width):
    covered = np.zeros((height, width), int)
    for w in tile_windows(height, width, 512):
        covered[w.row_off : w.row_off + w.height, w.col_off : w.col_off + w.width] += 1
        assert (w.height, w.width) == (min(512, height), min(512, width))
    assert covered.min() >= 1


def test_box_round_trip_to_pixels_and_map_coordinates():
    scene = sar_scene(np.zeros((1300, 700), bool), seed=0)
    box = (600.0, 1200.0, 650.0, 1290.0)  # full-scene pixels, inside the last chip
    window = tile_windows(scene.height, scene.width, 512)[-1]
    assert (window.row_off, window.col_off) == (788, 188)

    back = box_1000_to_px(box_px_to_1000(box, window), window)
    np.testing.assert_allclose(back, box, atol=512 / 1000)  # half a unit of the 0-1000 scale

    geo = box_px_to_geo(box, scene.transform)
    assert geo == (506_000, 2_487_100, 506_500, 2_488_000)
    np.testing.assert_allclose(box_geo_to_px(geo, scene.transform), box, atol=1e-6)

    # The chip's own transform gives the same map coordinates.
    local = (box[0] - window.col_off, box[1] - window.row_off, box[2] - window.col_off, box[3] - window.row_off)
    np.testing.assert_allclose(box_px_to_geo(local, crop(scene, window).transform), geo)
