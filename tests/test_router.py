import datetime as dt
import logging
from dataclasses import replace

import numpy as np
import pytest

from conftest import optical_scene, sar_scene
from satquery.router import route

DAY = dt.date(2020, 8, 1)
SAR = sar_scene(np.zeros((8, 8), bool), seed=0, date=DAY)
SAR_LATER = replace(SAR, date=dt.date(2020, 8, 13))
OPTICAL = optical_scene(8, date=DAY)


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply, self.calls = reply, 0

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        return self.reply


def test_rule_1_override_wins_over_everything():
    decision = route("Where is the flood?", [SAR, SAR_LATER], task="vqa")
    assert (decision.task, decision.method) == ("vqa", "override")
    with pytest.raises(ValueError, match="unknown task"):
        route("q", [SAR], task="segmentation")


def test_rule_2_two_dates_is_change_vqa_even_with_location_wording():
    decision = route("Where did it flood?", [SAR, SAR_LATER])
    assert decision.task == "change_vqa" and "2020-08-13" in decision.reason


def test_rule_3_sar_and_optical_of_one_date_is_fusion():
    assert route("Where is the rice?", [SAR, OPTICAL]).task == "fusion"
    later = replace(OPTICAL, date=dt.date(2020, 8, 2))
    assert route("Is this rice?", [SAR, later]).task == "change_vqa"
    assert route("Is this rice?", [SAR, later], same_date_tolerance_days=1).task == "fusion"
    assert "date unknown" in route("Is this rice?", [SAR, replace(OPTICAL, date=None)]).reason


@pytest.mark.parametrize(
    "query",
    ["Where is the river?", "Locate the port", "find ships", "Show me the dam", "Mark the fields",
     "Outline the lake", "Draw a box around the bridge", "Which part is flooded?"],
)  # fmt: skip
def test_rule_4_location_wording_is_grounding(query):
    assert route(query, [SAR]).task == "grounding"


@pytest.mark.parametrize(
    "query", ["How many ships are there?", "What does this image show?", "Is the boxer stadium open?", "Name a landmark"]
)
def test_rule_5_everything_else_is_vqa(query):
    decision = route(query, [SAR])
    assert (decision.task, decision.method) == ("vqa", "default")


def test_rule_6_llm_decides_only_when_no_rule_matches():
    llm = FakeLLM(" grounding\n")
    assert route("I need the airport position", [SAR], llm=llm).task == "grounding" and llm.calls == 1
    assert route("Where is the airport?", [SAR], llm=llm).method == "rule" and llm.calls == 1


@pytest.mark.parametrize("reply", ["segmentation", "I think grounding", "", "change_vqa"])
def test_rule_6_bad_llm_label_falls_back_to_vqa(reply):
    decision = route("Tell me about the airport", [SAR], llm=FakeLLM(reply))
    assert (decision.task, decision.method) == ("vqa", "llm_invalid")


def test_every_decision_is_logged_with_its_reason(caplog):
    with caplog.at_level(logging.INFO, logger="satquery.router"):
        route("find ships", [SAR])
    assert "task=grounding" in caplog.text and "location wording" in caplog.text
