import datetime as dt
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import GRID, UTM, optical_scene, sar_scene
from satquery.__main__ import main
from satquery.io import make_scene
from satquery.llm import NullLLM
from satquery.pipeline import Pipeline


class MockVLM:
    """Returns canned text and records what it was shown."""

    def __init__(self, reply, adapters=("grounding", "change_vqa")):
        self.reply, self.adapters = reply, adapters
        self.calls = []

    def set_task(self, task):
        return task if task in self.adapters else None

    def ask(self, images, prompt):
        self.calls.append(([np.asarray(i) for i in images], prompt))
        return self.reply(len(self.calls)) if callable(self.reply) else self.reply


def run(cfg, reply, query, inputs, **kwargs):
    vlm = MockVLM(reply)
    return Pipeline(cfg, vlm, NullLLM()).answer(query, inputs, **kwargs), vlm


def test_change_question_end_to_end(flood_pair, cfg):
    before, after, _ = flood_pair
    reply = (
        '<think>dark area on the right</think>{"changed": true, "answer": "The east is flooded.", '
        '"regions": [[600, 0, 1000, 1000]]}'
    )
    out, vlm = run(cfg, reply, "What changed?", [after, before])  # wrong order on purpose

    assert out["route"]["task"] == "change_vqa" and out["adapter"] == "change_vqa"
    assert [i["date"] for i in out["images"]] == ["2020-08-01", "2020-08-13"]  # sorted by date
    assert out["raw"] == reply and out["parsed"]["changed"] is True
    assert out["parsed"]["regions"][0]["measurements"] is None
    region = out["verified"]["regions"][0]
    assert region["status"] == "unchecked" and region["box_px"] == (120, 0, 200, 200)
    assert region["measurements"]["change_after_minus_before"]["VV_db"] == pytest.approx(-10, abs=0.3)
    assert out["render_settings"][0]["stretch"] == "joint"
    assert out["render_settings"][0]["ranges"] == out["render_settings"][1]["ranges"]

    final = json.loads(out["final"])  # the null LLM returns the verified JSON
    assert final["result"]["answer"] == "The east is flooded." and "raw" not in final["result"]
    json.dumps(out)  # the whole result is serialisable

    ((images, prompt),) = vlm.calls
    assert len(images) == 2 and images[0].shape == (200, 200, 3)
    assert "Media-1: before image: " in prompt and "Question: What changed?" in prompt


def test_grounding_on_a_large_scene_maps_chips_back(cfg):
    scene = sar_scene(np.zeros((600, 1000), bool), seed=0)
    cfg["tiling"]["chip_size"] = 512

    def reply(call):
        box = '{"label": "field", "bbox_2d": [500, 500, 600, 600]}' if call == 4 else ""
        return f'{{"objects": [{box}]}}'

    out, vlm = run(cfg, reply, "Where is the field?", [scene])
    assert len(vlm.calls) == 4 and out["route"]["task"] == "grounding"
    (field,) = out["verified"]["objects"]
    np.testing.assert_allclose(field["box_px"], (488 + 256, 88 + 256, 488 + 307.2, 88 + 307.2))
    assert field["box_geo"][0] == pytest.approx(500_000 + 10 * 744)
    assert field["measurements"]["scenes"][0]["VV_db_mean"] == pytest.approx(-10.5, abs=0.5)


def test_empty_chips_are_skipped_and_too_many_chips_raise(cfg):
    data = np.full((1, 600, 600), -10.0)
    data[:, :, 80:] = np.nan
    scene = make_scene(data, ("VV",), "dB", "sentinel1", crs=UTM, transform=GRID)
    cfg["tiling"]["chip_size"] = 300
    _, vlm = run(cfg, '{"answer": "x"}', "What is this?", [scene])
    assert len(vlm.calls) == 2
    cfg["tiling"]["max_chips"] = 1
    with pytest.raises(ValueError, match="max_chips"):
        run(cfg, '{"answer": "x"}', "What is this?", [scene])


def test_fusion_shows_sar_first_and_reports_the_base_model(cfg):
    day = dt.date(2020, 8, 1)
    inputs = [optical_scene(date=day), sar_scene(np.zeros((200, 200), bool), seed=0, date=day)]
    out, vlm = run(cfg, '{"answer": "rice", "views_used": ["sar"]}', "Is this rice?", inputs)
    assert out["route"]["task"] == "fusion" and out["adapter"] is None
    assert [s["view"] for s in out["render_settings"]] == ["dual_pol", "true_color"]
    assert "Media-1: sar image: Sentinel-1" in vlm.calls[0][1] and out["verified"]["views_used"] == ("sar",)


def test_unparsed_output_reaches_the_llm_as_unparsed(cfg):
    out, _ = run(cfg, "I am not sure.", "How many ships?", [sar_scene(np.zeros((50, 50), bool), seed=0)])
    assert out["raw"] == "I am not sure." and out["parsed"]["parsed"] is False
    assert json.loads(out["final"])["result"]["parsed"] is False and "I am not sure" not in out["final"]


def test_wrong_inputs_give_clear_errors(flood_pair, cfg):
    before, after, _ = flood_pair
    with pytest.raises(ValueError, match="grounding takes one image"):
        run(cfg, "{}", "q", [before, after], task="grounding")
    with pytest.raises(ValueError, match="takes two images"):
        run(cfg, "{}", "q", [before], task="change_vqa")
    with pytest.raises(ValueError, match="one sensor"):
        run(cfg, "{}", "q", [before, optical_scene(date=dt.date(2020, 9, 1))])
    with pytest.raises(ValueError, match="at least one image"):
        run(cfg, "{}", "q", [])


def test_llm_fallback_uses_the_config_flag(cfg):
    scene = replace(sar_scene(np.zeros((20, 20), bool), seed=0), date=None)
    cfg["router"]["llm_fallback"] = True
    out, _ = run(cfg, '{"answer": "x"}', "Describe it", [scene])
    assert out["route"]["method"] == "llm_invalid"  # the null LLM never returns a label


def test_command_line(tmp_path, cfg, capsys):
    Image.new("RGB", (64, 64), (10, 80, 20)).save(tmp_path / "park.png")
    pipeline = Pipeline(cfg, MockVLM('{"answer": "a park"}'), NullLLM())
    config = str(Path(__file__).parents[1] / "config.yaml")
    args = ["ask", "--query", "What is this?", "--image", str(tmp_path / "park.png"), "--config", config]
    assert main(args, pipeline) == 0
    assert json.loads(capsys.readouterr().out)["result"]["answer"] == "a park"
    assert main([*args, "--json", "--date", "2024-05-01", "--task", "vqa"], pipeline) == 0
    full = json.loads(capsys.readouterr().out)
    assert full["route"]["method"] == "override" and full["images"][0]["date"] == "2024-05-01"
    with pytest.raises(SystemExit):
        main([*args, "--date", "2024-05-01", "--date", "2024-05-02"], pipeline)
