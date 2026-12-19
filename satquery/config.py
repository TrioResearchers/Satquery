"""Load config.yaml. The result is a plain nested dict; config.yaml documents every key."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

Config = dict[str, Any]

SECTIONS = ("vlm", "backbones", "adapters", "llm", "router", "io", "render", "tiling", "training")


def load_config(path: str | Path = "config.yaml") -> Config:
    """Read the YAML file and check the few values that are easy to mistype."""
    cfg: Config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [s for s in SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"{path}: missing sections {missing}")
    if cfg["vlm"]["backbone"] not in cfg["backbones"]:
        raise ValueError(f"vlm.backbone {cfg['vlm']['backbone']!r} is not one of {list(cfg['backbones'])}")
    if cfg["llm"]["backend"] is None:  # an unquoted `null` in YAML is None
        cfg["llm"]["backend"] = "null"
    return cfg
