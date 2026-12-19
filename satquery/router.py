"""Choose the task for a query. Plain rules first; a text LLM only if the config allows it."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from satquery import TASKS
from satquery.io import Scene

if TYPE_CHECKING:
    from satquery.llm import TextLLM

log = logging.getLogger(__name__)

LOCATION_WORDS = re.compile(
    r"\b(where|locat(?:e|es|ed|ing|ion|ions)|find|show|mark|outline|box(?:es)?|which parts?)\b", re.IGNORECASE
)
# "What does this image show?" asks for a description, not for a place.
DESCRIPTIVE_SHOW = re.compile(r"\b(?:do|does|did)\b[^?.]*\bshow\b", re.IGNORECASE)

ROUTER_SYSTEM_PROMPT = """You choose the task for a question about satellite images. Reply with exactly one label and nothing else.
vqa: a question answered in words
grounding: the user wants the position of something
change_vqa: the user compares two dates
fusion: the user wants radar and optical images of one date used together"""


@dataclass(frozen=True)
class RouteDecision:
    task: str
    reason: str
    method: str  # "override", "rule", "default", "llm" or "llm_invalid"


def route(
    query: str,
    inputs: Sequence[Scene],
    task: str | None = None,
    llm: TextLLM | None = None,
    same_date_tolerance_days: int = 0,
) -> RouteDecision:
    """Apply the rules in order; the first match wins. Pass `llm` to enable the LLM fallback."""
    decision = _decide(query, inputs, task, llm, same_date_tolerance_days)
    log.info("route: task=%s method=%s reason=%s query=%r", decision.task, decision.method, decision.reason, query)
    return decision


def _decide(
    query: str, inputs: Sequence[Scene], task: str | None, llm: TextLLM | None, tolerance: int
) -> RouteDecision:
    if task is not None:
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}, use one of {TASKS}")
        return RouteDecision(task, "task given by the user", "override")

    dates = sorted({s.date for s in inputs if s.date})
    if len(dates) >= 2 and (dates[-1] - dates[0]).days > tolerance:
        return RouteDecision("change_vqa", f"two acquisition dates: {dates[0]} and {dates[-1]}", "rule")

    if any(s.is_sar for s in inputs) and any(not s.is_sar for s in inputs):
        known = all(s.date for s in inputs)
        reason = "SAR and optical images of the same date" if known else "SAR and optical images, date unknown"
        return RouteDecision("fusion", reason, "rule")

    if (word := LOCATION_WORDS.search(query)) and not _only_descriptive_show(query):
        return RouteDecision("grounding", f"location wording: {word.group(0)!r}", "rule")

    if llm is None:
        return RouteDecision("vqa", "no other rule matched", "default")
    return _ask_llm(query, inputs, llm)


def _only_descriptive_show(query: str) -> bool:
    words = {w.lower() for w in LOCATION_WORDS.findall(query)}
    return words == {"show"} and DESCRIPTIVE_SHOW.search(query) is not None


def _ask_llm(query: str, inputs: Sequence[Scene], llm: TextLLM) -> RouteDecision:
    """Anything but exactly one usable label becomes vqa."""
    reply = llm.generate(ROUTER_SYSTEM_PROMPT, f"Number of images: {len(inputs)}\nQuestion: {query}").strip()
    if reply not in TASKS:
        return RouteDecision("vqa", f"the LLM gave no valid label: {reply[:80]!r}", "llm_invalid")
    if reply in ("change_vqa", "fusion") and len(inputs) < 2:
        return RouteDecision("vqa", f"the LLM chose {reply}, which needs two images", "llm_invalid")
    return RouteDecision(reply, "chosen by the LLM", "llm")
