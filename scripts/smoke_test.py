"""Check that the real VLM loads and answers. Uses a drawn test picture unless you pass --image.

    uv run python scripts/smoke_test.py [--backbone lfm2_5_vl_3b] [--image scene.png]

Three calls: one image; the same image twice (does multi-image input work?); one grounding query.
The weights are downloaded on the first run. No adapters are used. The exit code is 1 if an answer
cannot be parsed, or if the box for the drawn circle is wrong.
"""

from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw

from satquery.config import load_config
from satquery.io import make_scene
from satquery.tasks import box_iou, build_prompt, parse, result_to_dict
from satquery.vlm import VLM


CIRCLE = (40, 150, 220, 360)  # x0, y0, x1, y1 in pixels


def drawn_picture() -> Image.Image:
    """Green background, a blue ellipse on the left and a grey square on the right."""
    image = Image.new("RGB", (512, 512), (70, 120, 60))
    draw = ImageDraw.Draw(image)
    draw.ellipse(CIRCLE, fill=(20, 50, 140))
    draw.rectangle((350, 200, 430, 280), fill=(190, 190, 190))
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--backbone", help="a key of `backbones` in the config")
    parser.add_argument("--image", help="PNG or JPEG to use instead of the drawn picture")
    parser.add_argument("--object", default="the blue circle", help="what to look for in the grounding call")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB") if args.image else drawn_picture()
    scene = make_scene(np.asarray(image).transpose(2, 0, 1), ("R", "G", "B"), "display", "rgb")
    vlm = VLM(load_config(args.config), args.backbone)
    print(f"loaded {vlm.model_id} on {vlm.model.device} as {vlm.dtype}\n")

    view = "satellite image in true colour."
    calls = [
        ("one image", "vqa", [image], "What is in this image?"),
        ("the same image twice", "vqa", [image, image], "Are Media-1 and Media-2 identical? Answer yes or no."),
        ("grounding", "grounding", [image], args.object),
    ]
    ok = True
    for title, task, images, query in calls:
        raw = vlm.ask(images, build_prompt(task, query, [view] * len(images)))
        result = parse(task, raw, scene)
        shown = {k: v for k, v in result_to_dict(result).items() if k != "raw"}
        print(f"--- {title}: {query}\nraw:    {raw!r}\nparsed: {shown}\n")
        ok = ok and result.parsed
    if not args.image and args.object == "the blue circle":
        iou = max((box_iou(o.box_px, CIRCLE) for o in result.objects), default=0.0)
        print(f"IoU with the true box of the circle: {iou:.2f}")
        ok = ok and iou >= 0.5
    print("smoke test passed" if ok else "smoke test FAILED: read the raw text above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
