"""One wrapper for both backbones: images and a prompt in, raw text out."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from satquery.adapters import activate, load_task_adapters


def build_messages(images: Sequence[Image.Image | None], prompt: str) -> list[dict[str, Any]]:
    """Chat messages for one user turn, in the layout Liquid documents.

    One image: the image, then the prompt. Several images: "Media-1", image, "Media-2", image, ...,
    then the prompt. `None` leaves an empty image slot, which TRL fills during training.
    """
    if not images:
        raise ValueError("the VLM needs at least one image")
    slots = [{"type": "image"} if image is None else {"type": "image", "image": image} for image in images]
    if len(slots) == 1:
        return [{"role": "user", "content": [slots[0], {"type": "text", "text": prompt}]}]
    content: list[dict[str, Any]] = []
    for i, slot in enumerate(slots, start=1):
        label = f"Media-{i}\n" if i == 1 else f"\nMedia-{i}\n"
        content += [{"type": "text", "text": label}, slot]
    return [{"role": "user", "content": [*content, {"type": "text", "text": f"\n{prompt}"}]}]


class VLM:
    """Loads the backbone named in config.yaml once. Adapters are added on top of it."""

    def __init__(self, cfg: dict[str, Any], backbone: str | None = None) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        settings, spec = cfg["vlm"], cfg["backbones"][backbone or cfg["vlm"]["backbone"]]
        self.model_id: str = spec["model_id"]
        self.sampling: dict[str, Any] = spec["sampling"]
        self.max_new_tokens: int = settings["max_new_tokens"]
        self.dtype = getattr(torch, settings["dtype"])
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, revision=spec["revision"], trust_remote_code=spec["trust_remote_code"]
        )
        # Always the model class of Transformers. The one in the LFM3-VL-2B repository gives garbage after
        # the first token with transformers 5.24.1, because its generation cache is broken there.
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            revision=spec["revision"],
            trust_remote_code=False,
            dtype=self.dtype,
            device_map={"": settings["device"]},
        ).eval()
        # LFM3-VL has the switch in its chat template; LFM2.5-VL never thinks and has none.
        has_switch = "enable_thinking" in (self.processor.chat_template or "")
        self.template_kwargs = {"enable_thinking": settings["enable_thinking"]} if has_switch else {}
        self.adapters: tuple[str, ...] = ()

    def load_adapters(self, directory: str | Path) -> None:
        """Load adapters/<task>/ for every task that has one."""
        self.model, self.adapters = load_task_adapters(self.model, directory)

    def set_task(self, task: str | None) -> str | None:
        """Switch to the adapter of a task. Returns its name, or None when the base model answers."""
        name = task if task in self.adapters else None
        if self.adapters:
            activate(self.model, name)
        return name

    def ask(
        self, images: list[Image.Image], prompt: str, sample: bool = False, max_new_tokens: int | None = None
    ) -> str:
        """Return the raw text, including a <think> block if thinking is on.

        Greedy by default. Both modes use the repetition penalty of the model card.
        """
        import torch

        inputs = self.processor.apply_chat_template(
            build_messages(images, prompt),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **self.template_kwargs,
        ).to(self.model.device, dtype=self.dtype)
        if sample:
            decoding = {"do_sample": True, **self.sampling}
        else:
            decoding = {"do_sample": False, "repetition_penalty": self.sampling["repetition_penalty"]}
        with torch.inference_mode():
            output = self.model.generate(**inputs, **decoding, max_new_tokens=max_new_tokens or self.max_new_tokens)
        prompt_length = inputs["input_ids"].shape[1]
        text = self.processor.decode(output[0, prompt_length:], skip_special_tokens=True)
        # With thinking on, the template already wrote "<think>". Put it back so that the parser can
        # recognise reasoning that was cut off by max_new_tokens.
        opened = self.processor.decode(output[0, prompt_length - 1 : prompt_length]).strip() == "<think>"
        return f"<think>{text}" if opened else text
