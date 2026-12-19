"""Adapter tests.

The CPU tests use tiny models with random weights, built from the native Transformers classes of both
backbones. The GPU tests use the real weights, and only if they are already in the Hugging Face cache.
"""

import logging

import pytest

from satquery import TASKS
from satquery.tasks import build_prompt, find_json
from smoke_test import drawn_picture

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from satquery.adapters import (  # noqa: E402
    activate,
    choose_targets,
    describe_candidates,
    find_candidates,
    init_adapters,
    load_task_adapters,
)

SMALL = dict(hidden_size=32, intermediate_size=48, num_attention_heads=4, num_key_value_heads=2)
TOKENS = dict(vocab_size=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)


def tiny_lfm3():
    text = dict(
        SMALL, **TOKENS, model_type="lfm3", head_dim=8, num_hidden_layers=3,
        layer_types=["conv", "full_attention", "sliding_attention"],
    )  # fmt: skip
    vision = dict(SMALL, num_hidden_layers=2, layer_types=["conv", "full_attention"])
    config = transformers.Lfm3VlConfig(
        text_config=text, vision_config=vision, projector_hidden_size=40,
        image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63,
    )  # fmt: skip
    return transformers.Lfm3VlForConditionalGeneration(config)


def tiny_lfm2():
    text = dict(
        SMALL, **TOKENS, model_type="lfm2", num_hidden_layers=3, layer_types=["conv", "full_attention", "conv"],
        block_auto_adjust_ff_dim=False,
    )  # fmt: skip
    vision = dict(
        model_type="siglip2_vision_model", hidden_size=32, intermediate_size=48, num_attention_heads=4,
        num_hidden_layers=2, num_patches=16, vision_use_head=False,
    )  # fmt: skip
    config = transformers.Lfm2VlConfig(
        text_config=text, vision_config=vision, projector_hidden_size=40, image_token_id=60
    )
    return transformers.Lfm2VlForConditionalGeneration(config)


@pytest.fixture(params=[tiny_lfm3, tiny_lfm2], ids=["lfm3_vl", "lfm2_vl"])
def make_model(request):
    def make():
        torch.manual_seed(0)
        model = request.param().eval()
        model.config._name_or_path = model.name_or_path = "tiny"
        return model

    return make


def generate(model):
    """Greedy generation from a text prompt; returns tokens and logits."""
    ids = torch.tensor([[1, 5, 9, 13, 17]])
    out = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=8,
        return_dict_in_generate=True, output_logits=True,
    )  # fmt: skip
    return out.sequences, torch.stack(out.logits)


def test_targets_are_language_attention_mlp_and_projector(make_model):
    candidates = find_candidates(make_model())
    roles = {c.name: (c.component, c.role) for c in candidates}
    targets = choose_targets(candidates)
    assert {roles[t] for t in targets} == {("language", "attention"), ("language", "mlp"), ("projector", "projector")}
    # out_proj also exists in the convolutions and the vision encoder; only the attention one may be chosen.
    assert not any(".conv." in t or "vision" in t or t.endswith(("lm_head", "g_proj")) for t in targets)

    with_conv = set(choose_targets(candidates, include_short_conv=True)) - set(targets)
    assert {roles[t] for t in with_conv} == {("language", "short_conv")}
    with_vision = set(choose_targets(candidates, include_vision=True)) - set(targets)
    assert {roles[t][0] for t in with_vision} == {"vision"}
    assert "model.multi_modal_projector.linear_1" in describe_candidates(candidates, targets)


def test_choose_targets_fails_on_an_unknown_architecture():
    with pytest.raises(ValueError, match="no .* layers found"):
        choose_targets(find_candidates(torch.nn.Sequential(torch.nn.Linear(2, 2))))


def test_untrained_adapters_do_not_change_the_output(make_model, cfg, tmp_path):
    tokens, logits = generate(make_model())
    init_adapters(make_model(), cfg["adapters"], tmp_path)
    assert all((tmp_path / task / "adapter_model.safetensors").is_file() for task in TASKS)

    model, loaded = load_task_adapters(make_model(), tmp_path)
    assert loaded == TASKS
    for task in TASKS:
        activate(model, task)
        new_tokens, new_logits = generate(model)
        assert torch.equal(new_tokens, tokens) and torch.equal(new_logits, logits), task


def test_lora_is_added_to_exactly_the_chosen_layers(make_model, cfg, tmp_path):
    expected = choose_targets(find_candidates(make_model()))
    init_adapters(make_model(), cfg["adapters"], tmp_path)
    model, _ = load_task_adapters(make_model(), tmp_path)
    with_lora = [n.removeprefix("base_model.model.") for n, m in model.named_modules() if hasattr(m, "lora_A")]
    assert sorted(with_lora) == sorted(expected)


def test_switching_uses_one_adapter_at_a_time(make_model, cfg, tmp_path):
    _, base = generate(make_model())
    init_adapters(make_model(), cfg["adapters"], tmp_path)
    model, _ = load_task_adapters(make_model(), tmp_path)
    with torch.no_grad():  # stand-in for a trained vqa adapter
        for name, weight in model.named_parameters():
            if "lora_B.vqa" in name:
                weight.fill_(0.1)
    activate(model, "vqa")
    assert not torch.equal(generate(model)[1], base)
    for task in ("grounding", None):
        activate(model, task)
        assert torch.equal(generate(model)[1], base)
    activate(model, "vqa")
    assert not torch.equal(generate(model)[1], base)
    assert not any(p.requires_grad for p in model.parameters())


def test_missing_adapters_are_skipped_and_wrong_backbones_rejected(make_model, cfg, tmp_path, caplog):
    init_adapters(make_model(), cfg["adapters"], tmp_path, tasks=("grounding",))
    with caplog.at_level(logging.WARNING):
        _, loaded = load_task_adapters(make_model(), tmp_path)
    assert loaded == ("grounding",) and "the base model will answer vqa" in caplog.text
    other = make_model()
    other.config._name_or_path = "another/backbone"
    with pytest.raises(ValueError, match="was made for tiny"):
        load_task_adapters(other, tmp_path)


def weights_are_cached(cfg) -> bool:
    from huggingface_hub import try_to_load_from_cache

    spec = cfg["backbones"][cfg["vlm"]["backbone"]]
    return isinstance(try_to_load_from_cache(spec["model_id"], "model.safetensors", revision=spec["revision"]), str)


@pytest.fixture
def real_vlm_class(cfg):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    if not weights_are_cached(cfg):
        pytest.skip("VLM weights are not in the cache; run scripts/smoke_test.py once to download them")
    from satquery.vlm import VLM

    return VLM


def real_outputs(vlm):
    """Answers for one image and for two images. They must be usable: garbage equal to garbage proves nothing."""
    image = drawn_picture()
    view = "satellite image in true colour."
    prompts = [([image], "What shapes are in this image?"), ([image, image], "Are Media-1 and Media-2 identical?")]
    replies = [vlm.ask(i, build_prompt("vqa", q, [view] * len(i)), max_new_tokens=64) for i, q in prompts]
    assert all(find_json(r)[0] for r in replies), replies
    return replies


@pytest.mark.gpu
def test_real_backbone_is_unchanged_by_untrained_adapters(cfg, tmp_path, real_vlm_class):
    vlm = real_vlm_class(cfg)
    base = real_outputs(vlm)
    init_adapters(vlm.model, cfg["adapters"], tmp_path)
    vlm = real_vlm_class(cfg)
    vlm.load_adapters(tmp_path)
    for task in TASKS:
        assert vlm.set_task(task) == task
        assert real_outputs(vlm) == base, task


@pytest.mark.gpu
def test_real_backbone_gives_the_same_text_with_and_without_cache(cfg, real_vlm_class):
    vlm = real_vlm_class(cfg)
    with_cache = real_outputs(vlm)
    vlm.model.generation_config.use_cache = False
    assert real_outputs(vlm) == with_cache
