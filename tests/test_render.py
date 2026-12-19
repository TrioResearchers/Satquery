import numpy as np
import pytest

from conftest import optical_scene, sar_scene
from satquery.io import make_scene
from satquery.render import VIEWS, channel, lee_filter_db, render, render_scenes, stretch_settings


def brightness(rendering, mask):
    return np.asarray(rendering.image)[mask].mean()


@pytest.mark.parametrize("view", ["vv_gray", "dual_pol"])
def test_flood_changes_dry_land_brightness_only_with_separate_stretch(flood_pair, cfg, view):
    before, after, dry = flood_pair
    shift = {}
    for stretch in ("separate", "joint", "fixed"):
        a, b = render_scenes([before, after], cfg["render"], view=view, stretch=stretch)
        shift[stretch] = abs(brightness(a, dry) - brightness(b, dry))
    assert shift["separate"] > 10
    assert shift["joint"] < 2
    assert shift["fixed"] < 2


def test_joint_stretch_shares_one_range_and_separate_does_not(flood_pair, cfg):
    joint = stretch_settings(flood_pair[:2], "dual_pol", cfg["render"], "joint")
    separate = stretch_settings(flood_pair[:2], "dual_pol", cfg["render"], "separate")
    assert joint[0].ranges == joint[1].ranges
    assert separate[0].ranges != separate[1].ranges


def test_fixed_stretch_uses_config_windows(flood_pair, cfg):
    settings = stretch_settings(flood_pair[:1], "dual_pol", cfg["render"], "fixed")[0]
    assert settings.ranges == ((-25, 0), (-32, -5), (0, 15))


def test_vv_gray_repeats_vv_and_dual_pol_orders_channels(cfg):
    data = np.stack([np.full((4, 4), -12.5), np.full((4, 4), -32.0)])
    scene = make_scene(data, ("VV", "VH"), "dB", "sentinel1")
    gray = np.asarray(render_scenes([scene], cfg["render"], "vv_gray", "fixed")[0].image)
    assert (gray[..., 0] == gray[..., 1]).all() and (gray[..., 0] == gray[..., 2]).all()
    dual = np.asarray(render_scenes([scene], cfg["render"], "dual_pol", "fixed")[0].image)
    assert tuple(dual[0, 0]) == (128, 0, 255)  # VV mid-range, VH at its minimum, VV-VH = 19.5 dB


def test_lee_filter_smooths_the_rendering_and_keeps_calibrated_data(cfg):
    scene = sar_scene(np.zeros((64, 64), bool), seed=3)
    original = scene.data.copy()
    plain = render_scenes([scene], cfg["render"], "vv_gray", "fixed")[0]
    filtered = render_scenes([scene], {**cfg["render"], "lee_filter": True}, "vv_gray", "fixed")[0]
    assert np.asarray(filtered.image).std() < 0.5 * np.asarray(plain.image).std()
    assert filtered.settings.lee_filter and not plain.settings.lee_filter
    np.testing.assert_array_equal(scene.data, original)
    assert filtered.scene is scene


def test_lee_filter_keeps_flat_areas_edges_and_nodata():
    image = np.full((21, 21), -10.0, dtype=np.float32)
    image[:, 11:] = -25.0
    image[0, 0] = np.nan
    out = lee_filter_db(image, 5, 4.4)
    assert np.isnan(out[0, 0]) and np.isfinite(out[0, 1])
    np.testing.assert_allclose(out[10, 2], -10, atol=1e-4)
    np.testing.assert_allclose(out[10, 18], -25, atol=1e-4)


def test_optical_views_and_indices(cfg):
    scene = optical_scene()
    ndvi, ndwi = channel(scene, "NDVI"), channel(scene, "NDWI")
    assert ndvi[0, -1] == pytest.approx((0.40 - 0.04) / 0.44) and ndwi[0, 0] == pytest.approx(0.6)
    for view in ("true_color", "nir_false_color", "ndvi", "ndwi"):
        rendering = render_scenes([scene], cfg["render"], view)[0]
        assert rendering.image.size == (200, 200) and rendering.settings.channels == VIEWS[view]
    with pytest.raises(ValueError, match="B12"):
        render_scenes([scene], cfg["render"], "swir")


def test_nodata_is_black_and_ignored_by_the_stretch(cfg):
    data = np.full((1, 10, 10), -10.0)
    data[0, :, 5:] = -20.0
    data[0, 0, 0] = np.nan
    rendering = render_scenes([make_scene(data, ("VV",), "dB", "sentinel1")], cfg["render"])[0]
    assert rendering.settings.ranges[0] == pytest.approx((-20, -10))
    assert tuple(np.asarray(rendering.image)[0, 0]) == (0, 0, 0)


def test_render_settings_reproduce_the_picture(flood_pair, cfg):
    first = render_scenes(flood_pair[:2], cfg["render"])[1]
    again = render(first.scene, first.settings)
    np.testing.assert_array_equal(np.asarray(first.image), np.asarray(again.image))
