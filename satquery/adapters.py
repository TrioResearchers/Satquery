"""LoRA adapters: choose target modules by inspecting the model, create, load and switch.

LFM models mix attention and convolution layers. Layer names repeat between parts of the model
(`out_proj` can be in the attention, the short convolutions and the vision encoder), so targets are
chosen by full module path and by the class of the parent module, never from a list of layer names.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from satquery import TASKS

if TYPE_CHECKING:
    from peft import LoraConfig, PeftModel
    from torch import nn

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Candidate:
    """A linear layer that could get a LoRA adapter."""

    name: str  # full path in the model
    component: str  # "language", "projector", "vision" or "other"
    role: str  # "attention", "gate", "mlp", "short_conv", "projector" or "other"


def _component(name: str) -> str:
    for part, component in (("projector", "projector"), ("vision", "vision"), ("language_model", "language")):
        if part in name:
            return component
    return "other"


def _role(module: nn.Linear, parent: nn.Module, component: str) -> str:
    parent_class = type(parent).__name__
    if component == "projector":
        return "projector"
    if "Attention" in parent_class:
        # LFM3 attention also has a small gate layer with one output per head. It is not a projection.
        heads = getattr(getattr(parent, "config", None), "num_attention_heads", None)
        return "gate" if module.out_features == heads else "attention"
    if "MLP" in parent_class:
        return "mlp"
    return "short_conv" if "Conv" in parent_class else "other"


def find_candidates(model: nn.Module) -> list[Candidate]:
    """Classify every linear layer by where it is and by the class of its parent module."""
    from torch import nn

    modules = dict(model.named_modules())
    candidates = []
    for name, module in modules.items():
        if isinstance(module, nn.Linear):
            component = _component(name)
            parent = modules[name.rpartition(".")[0]]
            candidates.append(Candidate(name, component, _role(module, parent, component)))
    return candidates


def choose_targets(
    candidates: Sequence[Candidate], include_short_conv: bool = False, include_vision: bool = False
) -> list[str]:
    """Attention and MLP of the language model, plus the vision-language projector; more by flag."""
    roles = {"attention", "mlp"} | ({"short_conv"} if include_short_conv else set())
    components = {"language"} | ({"vision"} if include_vision else set())
    chosen = [c for c in candidates if c.role == "projector" or (c.component in components and c.role in roles)]
    if missing := {"attention", "mlp", "projector"} - {c.role for c in chosen}:
        raise ValueError(f"no {sorted(missing)} layers found; look at the model with scripts/init_adapters.py --list")
    return [c.name for c in chosen]


def describe_candidates(candidates: Sequence[Candidate], targets: Sequence[str]) -> str:
    """A table with one row per kind of layer; layer numbers are shown as *."""
    chosen = set(targets)
    rows = Counter((re.sub(r"\.\d+\.", ".*.", c.name), c.component, c.role, c.name in chosen) for c in candidates)
    lines = [f"{'LoRA':5} {'count':>5}  {'component':10} {'role':11} path"]
    for (path, component, role, selected), count in rows.items():
        lines.append(f"{'yes' if selected else '-':5} {count:5}  {component:10} {role:11} {path}")
    return "\n".join(lines)


def make_lora_config(model: nn.Module, cfg: dict[str, Any]) -> LoraConfig:
    """Print the candidates and build the LoRA config. `cfg` is the `adapters` section of config.yaml."""
    from peft import LoraConfig

    candidates = find_candidates(model)
    targets = choose_targets(candidates, cfg["include_short_conv"], cfg["include_vision"])
    print(describe_candidates(candidates, targets))
    return LoraConfig(
        r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"], target_modules=targets, task_type="CAUSAL_LM"
    )


def init_adapters(
    model: nn.Module, cfg: dict[str, Any], directory: str | Path, tasks: Sequence[str] = TASKS
) -> PeftModel:
    """Add one untrained adapter per task and save each to <directory>/<task>/."""
    from peft import get_peft_model

    config = make_lora_config(model, cfg)
    peft_model = get_peft_model(model, config, adapter_name=tasks[0])
    for task in tasks[1:]:
        peft_model.add_adapter(task, config)
    # PEFT writes an adapter that is not called "default" to a subfolder with its name.
    peft_model.save_pretrained(str(directory), selected_adapters=list(tasks))
    return peft_model


def load_task_adapters(model: nn.Module, directory: str | Path) -> tuple[nn.Module, tuple[str, ...]]:
    """Load <directory>/<task>/ for every task that has one. Returns the model and the loaded tasks."""
    from peft import PeftModel

    base_id = model.config._name_or_path
    loaded: list[str] = []
    for task in TASKS:
        path = Path(directory) / task
        config_file = path / "adapter_config.json"
        if not config_file.exists():
            log.warning("no adapter in %s, the base model will answer %s", path, task)
            continue
        trained_on = json.loads(config_file.read_text(encoding="utf-8"))["base_model_name_or_path"]
        if trained_on != base_id:
            raise ValueError(f"{path} was made for {trained_on}, but the loaded backbone is {base_id}")
        if isinstance(model, PeftModel):
            model.load_adapter(str(path), adapter_name=task)
        else:
            model = PeftModel.from_pretrained(model, str(path), adapter_name=task)
        loaded.append(task)
    return model.eval(), tuple(loaded)


def activate(model: PeftModel, task: str | None) -> None:
    """Use the adapter of one task, or the base model for None."""
    if task is None:
        model.base_model.disable_adapter_layers()
    else:
        model.base_model.enable_adapter_layers()
        model.set_adapter(task, inference_mode=True)
