"""Query and images in, checked answer out:

read -> route -> align -> render -> VLM with the task's adapter -> parse -> verify -> text LLM
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from satquery.io import Scene, align_to, crop, read_scene, tile_windows
from satquery.llm import SYSTEM_PROMPT, TextLLM, load_llm
from satquery.render import RenderSettings, default_view, render, stretch_settings
from satquery.router import route
from satquery.tasks import TaskResult, build_prompt, describe_view, merge_results, parse, result_to_dict
from satquery.verify import verify

log = logging.getLogger(__name__)


class VisionModel(Protocol):
    """What the pipeline needs from a VLM. `satquery.vlm.VLM` and the mock in the tests both have it."""

    def set_task(self, task: str | None) -> str | None: ...

    def ask(self, images: list[Image.Image], prompt: str) -> str: ...


def prepare_scenes(task: str, scenes: Sequence[Scene]) -> tuple[list[Scene], list[str]]:
    """Check the number and kind of images, put them in order and on one grid. Also returns their roles."""
    scenes = list(scenes)
    if task == "grounding" and len(scenes) != 1:
        raise ValueError("grounding takes one image; for two dates use change_vqa, for SAR plus optical use fusion")
    if task in ("grounding", "vqa") and len(scenes) == 1:
        return scenes, [""]
    if len(scenes) != 2:
        raise ValueError(f"{task} takes {'one or two images' if task == 'vqa' else 'two images'}, got {len(scenes)}")
    roles = ["", ""]
    if task == "change_vqa":
        if scenes[0].sensor != scenes[1].sensor:
            raise ValueError(
                "change_vqa compares two images of one sensor. For SAR plus optical use the fusion task, "
                "or raise router.same_date_tolerance_days if the dates are only a few days apart."
            )
        if scenes[0].date and scenes[1].date:
            scenes.sort(key=lambda s: s.date)
        else:
            log.warning("acquisition dates unknown: the first image is taken as 'before'")
        roles = ["before image", "after image"]
    if task == "fusion":
        if sorted(s.is_sar for s in scenes) != [False, True]:
            raise ValueError("fusion needs one SAR and one optical image")
        scenes.sort(key=lambda s: not s.is_sar)
        roles = ["sar image", "optical image"]
    return [scenes[0], align_to(scenes[1], scenes[0])], roles


def choose_render_settings(scenes: Sequence[Scene], cfg: dict[str, Any]) -> list[RenderSettings]:
    """Settings per scene. Two scenes of one sensor share the view, and the range if the stretch is joint."""
    if len({s.sensor for s in scenes}) == len(scenes):  # one scene, or different sensors
        return [stretch_settings([s], default_view(s, cfg), cfg)[0] for s in scenes]
    views = {default_view(s, cfg) for s in scenes}
    return stretch_settings(scenes, views.pop() if len(views) == 1 else "vv_gray", cfg)


def _rounded(value: Any) -> Any:
    """Copy of nested data with short floats, so that the text LLM sees readable numbers."""
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return [_rounded(v) for v in value] if isinstance(value, (list, tuple)) else value


def _scene_info(scene: Scene) -> dict[str, Any]:
    return {
        "source": scene.source,
        "sensor": scene.sensor,
        "date": scene.date.isoformat() if scene.date else None,
        "crs": scene.crs.to_string() if scene.crs else None,
        "size_px": [scene.width, scene.height],
        "history": list(scene.history),
    }


class Pipeline:
    def __init__(self, cfg: dict[str, Any], vlm: VisionModel, llm: TextLLM) -> None:
        self.cfg, self.vlm, self.llm = cfg, vlm, llm

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> Pipeline:
        """Load the real models named in config.yaml."""
        from satquery.vlm import VLM

        vlm = VLM(cfg)
        if cfg["adapters"]["enabled"]:
            vlm.load_adapters(cfg["adapters"]["dir"])
        return cls(cfg, vlm, load_llm(cfg["llm"]))

    def answer(self, query: str, inputs: Sequence[str | Path | Scene], task: str | None = None) -> dict[str, Any]:
        """Answer one question. The result can be written as JSON; README.md describes its keys."""
        if not inputs:
            raise ValueError("give at least one image")
        scenes = [s if isinstance(s, Scene) else read_scene(s, self.cfg["io"]) for s in inputs]
        router_cfg = self.cfg["router"]
        decision = route(
            query,
            scenes,
            task,
            llm=self.llm if router_cfg["llm_fallback"] else None,
            same_date_tolerance_days=router_cfg["same_date_tolerance_days"],
        )
        scenes, roles = prepare_scenes(decision.task, scenes)
        settings = choose_render_settings(scenes, self.cfg["render"])
        adapter = self.vlm.set_task(decision.task)
        parsed = self._ask_vlm(decision.task, query, scenes, roles, settings)
        verified = verify(parsed, scenes)
        images = [_scene_info(s) for s in scenes]
        return {
            "query": query,
            "route": asdict(decision),
            "adapter": adapter,
            "images": images,
            "render_settings": [asdict(s) for s in settings],
            "raw": parsed.raw,
            "parsed": result_to_dict(parsed),
            "verified": result_to_dict(verified),
            "final": self._write_answer(query, decision.task, images, verified),
        }

    def _ask_vlm(
        self, task: str, query: str, scenes: list[Scene], roles: list[str], settings: list[RenderSettings]
    ) -> TaskResult:
        """Ask about every chip that has valid pixels, and merge the results."""
        tiling = self.cfg["tiling"]
        windows = [
            w
            for w in tile_windows(scenes[0].height, scenes[0].width, tiling["chip_size"])
            if not all(crop(s, w).nodata_mask.all() for s in scenes)
        ]
        if not windows:
            raise ValueError("the images have no valid pixels")
        if len(windows) > tiling["max_chips"]:
            raise ValueError(f"{len(windows)} chips is more than tiling.max_chips; crop the scene or raise the limit")
        results = []
        for window in windows:
            views = [render(crop(s, window), chosen) for s, chosen in zip(scenes, settings)]
            prompt = build_prompt(task, query, [describe_view(v, role) for v, role in zip(views, roles)])
            raw = self.vlm.ask([v.image for v in views], prompt)
            results.append(parse(task, raw, scenes[0], window))
        return merge_results(results, windows)

    def _write_answer(self, query: str, task: str, images: list[dict[str, Any]], verified: TaskResult) -> str:
        """The text LLM gets the verified result without the raw VLM text, which it could mistake for facts."""
        result = {k: v for k, v in result_to_dict(verified).items() if k != "raw"}
        shown = [{k: i[k] for k in ("sensor", "date", "crs")} for i in images]
        payload = _rounded({"question": query, "task": task, "images": shown, "result": result})
        return self.llm.generate(SYSTEM_PROMPT, json.dumps(payload, indent=2, ensure_ascii=False))
