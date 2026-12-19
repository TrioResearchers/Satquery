import numpy as np
import pytest

from conftest import optical_scene
from satquery.io import make_scene
from satquery.tasks import parse
from satquery.verify import pixel_slices, verify


def one_box(scene, box="[700, 100, 900, 900]", task="grounding"):
    return parse(task, f'{{"objects": [{{"label": "x", "bbox_2d": {box}}}]}}', scene)


def test_sar_box_statistics(flood_pair):
    _, after, _ = flood_pair
    (region,) = verify(one_box(after), after).objects
    stats = region.measurements["scenes"][0]
    inside = after.band("VV")[20:180, 140:180]
    assert stats["VV_db_mean"] == pytest.approx(inside.mean(), abs=1e-4)
    assert stats["VV_db_std"] == pytest.approx(inside.std(), abs=1e-4)
    assert stats["VH_db_mean"] < stats["VV_db_mean"] < -18 and stats["valid_fraction"] == 1
    assert region.status == "unchecked" and region.measurements["measurable"]


def test_change_in_db_inside_the_box(flood_pair):
    before, after, _ = flood_pair
    result = parse("change_vqa", '{"changed": true, "answer": "flood", "regions": [[700, 100, 900, 900]]}', before)
    verified = verify(result, (before, after))
    change = verified.regions[0].measurements["change_after_minus_before"]
    assert change["VV_db"] == pytest.approx(-10, abs=0.5) and change["VH_db"] == pytest.approx(-10, abs=0.5)
    assert verified.status == "unchecked"


def test_optical_indices_inside_the_box():
    scene = optical_scene()
    (water,) = verify(one_box(scene, "[0, 0, 200, 1000]"), scene).objects
    stats = water.measurements["scenes"][0]
    assert stats["NDWI_mean"] == pytest.approx(0.6) and stats["NDVI_mean"] == pytest.approx(-1 / 3)
    assert "VV_db_mean" not in stats


def test_verify_is_pure(flood_pair):
    before, after, _ = flood_pair
    result = one_box(before)
    copy = before.data.copy()
    assert verify(result, (before, after)) == verify(result, (before, after))
    assert result.objects[0].measurements is None and result.status is None
    np.testing.assert_array_equal(before.data, copy)


def test_regions_without_calibrated_or_valid_pixels_are_not_measurable():
    picture = make_scene(np.zeros((3, 10, 10)), ("R", "G", "B"), "display", "rgb")
    assert verify(one_box(picture), picture).objects[0].measurements["measurable"] is False
    empty = make_scene(np.full((1, 10, 10), np.nan), ("VV",), "dB", "sentinel1")
    (region,) = verify(one_box(empty), empty).objects
    assert region.measurements["measurable"] is False
    assert region.measurements["scenes"][0]["VV_db_mean"] is None


def test_pixel_slices_cover_points_and_image_edges():
    assert pixel_slices((10, 20, 10, 20), 100, 100) == (slice(20, 21), slice(10, 11))
    assert pixel_slices((100, 100, 100, 100), 100, 100) == (slice(99, 100), slice(99, 100))
    assert pixel_slices((1.5, 2.5, 3.5, 4.5), 100, 100) == (slice(2, 5), slice(1, 4))
