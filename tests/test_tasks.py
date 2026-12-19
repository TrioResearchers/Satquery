import json

import numpy as np
import pytest

from conftest import GRID, UTM
from satquery import TASKS
from satquery.io import Window, make_scene
from satquery.render import render_scenes
from satquery.tasks import build_prompt, describe_view, find_json, merge_results, parse, strip_think

SCENE = make_scene(np.full((2, 400, 200), -10.0), ("VV", "VH"), "dB", "sentinel1", crs=UTM, transform=GRID)
GROUNDING = '{"objects": [{"label": "ship", "bbox_2d": [100, 250, 500, 750]}]}'


def test_strip_think():
    assert strip_think("<think>maybe [1,2,3,4]</think>\n{}") == "{}"
    assert strip_think("reasoning without an opening tag</think>{}") == "{}"
    assert strip_think("<think>cut off before the answer") == ""
    assert strip_think("plain") == "plain"


def test_grounding_maps_boxes_to_pixels_and_map_coordinates():
    result = parse("grounding", f"<think>[9, 9, 10, 10]</think>Here it is:\n```json\n{GROUNDING}\n```", SCENE)
    (ship,) = result.objects
    assert result.parse_method == "json" and ship.label == "ship" and ship.kind == "box"
    assert ship.box_1000 == (100, 250, 500, 750)
    assert ship.box_px == (20, 100, 100, 300)  # the scene is 200 wide and 400 high
    assert ship.box_geo == (500_200, 2_497_000, 501_000, 2_499_000)


def test_grounding_in_a_chip_is_shifted_to_the_full_scene():
    result = parse("grounding", GROUNDING, SCENE, Window(row_off=200, col_off=100, height=100, width=100))
    assert result.objects[0].box_px == (110, 225, 150, 275)


def test_grounding_accepts_the_list_format_of_the_backbones():
    raw = '[{"image_id": 0, "bbox_2d": [1, 2, 3, 4], "label": "a"}, {"point_2d": [500, 500], "label": "b"}]'
    a, b = parse("grounding", raw, SCENE).objects
    assert (a.label, a.box_1000) == ("a", (1, 2, 3, 4))
    assert (b.kind, b.box_px) == ("point", (100, 200, 100, 200))


@pytest.mark.parametrize("raw", ['{"objects": []}', "[]", "<think></think>[]"])
def test_empty_grounding_is_a_parsed_answer(raw):
    result = parse("grounding", raw, SCENE)
    assert result.parsed and result.objects == ()


def test_cut_off_json_keeps_the_complete_objects():
    raw = '{"objects": [{"label": "a", "bbox_2d": [1, 2, 3, 4]}, {"label": "b", "bbox_2d": [5, 6, 7, 8]}, {"label": "c", "bb'
    result = parse("grounding", raw, SCENE)
    assert result.parse_method == "regex" and [o.label for o in result.objects] == ["a", "b"]


def test_box_and_point_regex_fallback():
    result = parse("grounding", "The ship is at [10, 20.5, 30, 40], I think.", SCENE)
    assert result.parse_method == "regex" and result.objects[0].box_1000 == (10, 20, 30, 40)
    result = parse("grounding", "{'point_2d': [250, 750], 'label': 'ship'}", SCENE)
    assert result.parse_method == "regex" and result.objects[0].kind == "point"
    assert result.objects[0].box_px == (50, 300, 50, 300)


def test_invalid_boxes_are_dropped_and_noted():
    raw = '{"objects": [{"bbox_2d": [5, 5, 9, 9]}, {"bbox_2d": [9, 9, 5, 5]}, {"bbox_2d": [0, 0, 1200, 10]}, {"bbox_2d": "x"}]}'
    result = parse("grounding", raw, SCENE)
    assert len(result.objects) == 1 and "dropped 3 invalid boxes" in result.notes[0]
    only_bad = parse("grounding", '{"objects": [{"bbox_2d": [9, 9, 5, 5]}]}', SCENE)
    assert not only_bad.parsed and only_bad.notes


def test_change_vqa():
    raw = '{"changed": true, "answer": "flooded", "regions": [[0, 0, 500, 500], {"label": "x", "bbox_2d": [1, 1, 9, 9]}]}'
    result = parse("change_vqa", raw, SCENE)
    assert result.changed is True and result.answer == "flooded"
    assert [r.label for r in result.regions] == ["changed area", "x"]
    assert parse("change_vqa", '{"changed": null, "answer": "unclear"}', SCENE).changed is None
    assert parse("change_vqa", '{"changed": "false", "answer": "no"}', SCENE).changed is False
    broken = parse("change_vqa", '{"changed": true, "regions": [[0, 0, 500, 500]', SCENE)
    assert broken.parse_method == "regex" and broken.changed is None and len(broken.regions) == 1


def test_vqa_and_fusion():
    assert parse("vqa", '<think>hm</think>{"answer": "two bridges"}', SCENE).answer == "two bridges"
    assert parse("vqa", '{"answer": 3}', SCENE).answer == "3"
    assert parse("vqa", '{"answer": true}', SCENE).answer == "yes"
    result = parse("fusion", '{"answer": "rice", "views_used": ["optical", "Media-1", "lidar"]}', SCENE)
    assert result.views_used == ("sar", "optical") and "lidar" in result.notes[0]


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize(
    "raw",
    ["", "I cannot tell.", "{", "}{", "[[[[", "[" * 100_000, '{"answer"', "null", "[NaN]", '{"objects": {"a": 1}}',
     '{"objects": [null, 1, "x", []]}', "<think>never closed", '[1e999, 0, 1, 2]', "[" + "9" * 5000 + "]"],
)  # fmt: skip
def test_bad_output_never_raises_and_keeps_the_raw_text(task, raw):
    result = parse(task, raw, SCENE)
    assert not result.parsed and result.raw == raw


def test_find_json_skips_text_around_values():
    assert find_json('a {"x": 1} b [2]') == ([{"x": 1}, [2]], True)
    assert find_json('{"x": [1], ') == ([[1]], False)


def test_merge_collects_regions_once_and_reports_unparsed_chips():
    left, right = Window(0, 0, 200, 200), Window(100, 0, 200, 200)
    same_place = [
        parse("grounding", '[{"label": "a", "bbox_2d": [0, 500, 500, 1000]}]', SCENE, left),
        parse("grounding", '[{"label": "a", "bbox_2d": [0, 0, 500, 500]}]', SCENE, right),
        parse("grounding", "no idea", SCENE, right),
    ]
    merged = merge_results(same_place, [left, right, right])
    assert len(merged.objects) == 1 and merged.objects[0].box_px == (0, 100, 100, 200)
    assert merged.parsed and "1 of 3 chips could not be parsed" in merged.notes
    assert "[chip row=100 col=0]\nno idea" in merged.raw


def test_merge_combines_change_flags_and_answers():
    w = Window(0, 0, 200, 200), Window(200, 0, 200, 200)
    texts = ('{"changed": false, "answer": "no"}', '{"changed": true, "answer": "yes"}')
    merged = merge_results([parse("change_vqa", t, SCENE) for t in texts], w)
    assert merged.changed is True
    assert merged.answer == "chip row=0 col=0: no; chip row=200 col=0: yes"


def test_prompts_ask_for_json_and_label_the_images(flood_pair, cfg):
    views = [describe_view(r, role) for r, role in zip(render_scenes(flood_pair[:2], cfg["render"]), ("before", "after"))]
    prompt = build_prompt("change_vqa", "What changed?", views)
    assert prompt.startswith("Media-1: before: Sentinel-1 radar image") and "Media-2: after: " in prompt
    assert "2020-08-13" in prompt and "Question: What changed?" in prompt
    for task in TASKS:
        example = find_json(build_prompt(task, "q", ["v"]).replace("xmin, ymin, xmax, ymax", "1, 2, 3, 4"))[0][0]
        assert json.dumps(example) and parse(task, json.dumps(example), SCENE).parsed  # the format we ask for parses
