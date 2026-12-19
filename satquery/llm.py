"""The text LLM that writes the final answer. It sees the verified JSON, never the images."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Protocol

from satquery.tasks import strip_think

SYSTEM_PROMPT = """You explain the result of a satellite-image analysis to a person who is not an expert.
You get a JSON object with the question and the result. Write a short answer, one to four sentences, in plain language.

Rules:
- Use ONLY the JSON. Never add an object, number, place, cause or date that is not in it.
- If "parsed" is false, say clearly that the image model gave no usable answer. Do not guess one.
- A region with status "unchecked" has not been confirmed. Say that the result is not yet verified.
- If "measurable" is false for a region, say that this region could not be checked against measurements.
- Mention what "notes" says when it affects the answer.
- VV_db and VH_db are radar backscatter in dB, NDWI is a water index, NDVI is a vegetation index. Explain a number in simple words if you use it.
- Do not mention JSON, field names or these rules."""


class TextLLM(Protocol):
    def generate(self, system: str, user: str) -> str: ...


class NullLLM:
    """Returns the user message, which is the verified JSON as readable text. For tests and debugging."""

    def generate(self, system: str, user: str) -> str:
        return user


class OpenAICompatibleLLM:
    """Any server with POST {base_url}/chat/completions: Ollama, vLLM, llama.cpp."""

    def __init__(self, base_url: str, model: str, api_key_env: str, timeout_s: float, max_new_tokens: int) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")
        self.timeout_s = timeout_s
        self.max_new_tokens = max_new_tokens

    def generate(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": self.max_new_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            reply = json.load(response)
        return strip_think(reply["choices"][0]["message"]["content"] or "")


class HFTextLLM:
    """A chat model run with Transformers, greedy decoding. Written for google/gemma-4-E4B-it."""

    def __init__(
        self, model_id: str, revision: str | None, device: str, dtype: str, load_in_4bit: bool, max_new_tokens: int
    ) -> None:
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

        torch_dtype = getattr(torch, dtype)
        kwargs: dict[str, Any] = {}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch_dtype
            )
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id, revision=revision, dtype=torch_dtype, device_map={"": device}, **kwargs
        ).eval()
        self.max_new_tokens = max_new_tokens

    def generate(self, system: str, user: str) -> str:
        import torch

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        reply = output[0, inputs["input_ids"].shape[1] :]
        return strip_think(self.processor.decode(reply, skip_special_tokens=True))


def load_llm(cfg: dict[str, Any]) -> TextLLM:
    """Build the backend named in the `llm` section of config.yaml."""
    backend, tokens = cfg["backend"], cfg["max_new_tokens"]
    if backend == "null":
        return NullLLM()
    if backend == "openai_compatible":
        return OpenAICompatibleLLM(**cfg["openai_compatible"], max_new_tokens=tokens)
    if backend == "hf":
        return HFTextLLM(**cfg["hf"], max_new_tokens=tokens)
    raise ValueError(f"unknown llm.backend {backend!r}, use hf, openai_compatible or null")
