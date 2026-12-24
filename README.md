# satquery

Ask questions about satellite images in plain language. satquery is a research codebase: one small
vision-language model (VLM) looks at the images, with one LoRA adapter per task, and every region it
claims is measured against the calibrated data before a text model writes the answer.

```mermaid
flowchart TD
    input(["query + 1 or 2 images"])
    read["<b>read & calibrate</b><br/>SAR in dB, optical in reflectance<br/>(never overwritten)"]
    router["<b>router</b><br/>vqa · grounding · change_vqa · fusion"]
    render["<b>align & render</b><br/>RGB pictures, 512-pixel chips"]
    vlm["<b>VLM + task adapter</b><br/>LFM3-VL-2B (default) or LFM2.5-VL-3B<br/>→ raw text"]
    parse["<b>parse</b><br/>typed result: answer,<br/>boxes in pixels and map coordinates"]
    verify["<b>verify</b><br/>dB, NDVI and NDWI inside each box"]
    llm["<b>text LLM</b><br/>short answer for a non-expert,<br/>from the verified JSON only"]

    input --> read --> router --> render --> vlm --> parse --> verify --> llm
    read -. calibrated data .-> verify
```

**Status.** This is the untrained base. The adapters created by `init_adapters.py` do not change the
model's output until you train them, and `verify` measures regions but does not yet accept or reject
them: every status is `"unchecked"`. See [Limitations](#limitations).

**Contents:**
[Setup](#setup) ·
[Quick start](#quick-start) ·
[Tasks](#tasks) ·
[Output](#output) ·
[Input images](#input-images) ·
[Rendering](#rendering) ·
[Configuration](#configuration) ·
[Adapters](#adapters) ·
[Training data](#training-data) ·
[Training on Kaggle](#training-on-kaggle) ·
[Comparing backbones](#comparing-backbones) ·
[Evaluating an adapter](#evaluating-an-adapter) ·
[Tests](#tests) ·
[Code map](#code-map) ·
[Limitations](#limitations) ·
[Licences](#licences)

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/getting-started/installation/). Install uv first; it
downloads Python 3.11 for you if you do not have it.

```bash
git clone https://github.com/TrioResearchers/Satquery
cd Satquery
uv sync                            # create .venv with the exact versions in uv.lock
uv run pytest                      # no GPU and no model downloads needed
```

`uv run` uses the project's `.venv`, so you do not need to activate it. On Windows, `uv sync` installs the
CUDA 13.0 build of PyTorch. If your GPU driver is too old for it, update the driver, or change the index in
`pyproject.toml` to another one from [pytorch.org](https://pytorch.org/get-started/locally/) and run `uv sync` again.

| To | Run |
|---|---|
| add or remove a package | `uv add <package>`, `uv remove <package>` |
| add a package only for development | `uv add --dev <package>` |
| update one package within the limits in `pyproject.toml` | `uv lock --upgrade-package <package>`, then `uv sync` |

Commit `pyproject.toml` and `uv.lock` together. `requirements.txt` only points to `pyproject.toml`, for tools
that expect that file.

The models are downloaded from Hugging Face the first time they are used:

| Model | Role | Download | GPU memory for the weights |
|---|---|---|---|
| `LiquidAI/LFM3-VL-2B` | VLM, default | 3.8 GB | 3.8 GB |
| `LiquidAI/LFM2.5-VL-3B` | VLM, alternative | 6.2 GB | 6.2 GB |
| `google/gemma-4-E4B-it` | text LLM, default | 16.0 GB | about 9.2 GB in 4-bit |

Gemma stays large in 4-bit because its embedding tables are not quantised. Image and text
processing need memory on top of the weights.

## Quick start

Run all commands from the repository folder, because `config.yaml` is read from the current directory.

**1. Check the VLM.** This draws a simple test picture and asks three questions about it: one image,
the same image twice, and one grounding request. It ends with `smoke test passed` if all three answers
are usable and the box is in the right place.

```bash
uv run python scripts/smoke_test.py
```

**2. Ask a question.** The default configuration expects two GPUs: the VLM on `cuda:0` and the text
LLM on `cuda:1`. With one GPU, start with `--llm null`, which prints the verified JSON and loads no
text LLM:

```bash
uv run python -m satquery ask --query "Where is the water?" --image S1A_20200813.tif --llm null
```

With the text LLM, for two dates:

```bash
uv run python -m satquery ask --query "What changed?" --image S1A_20200801.tif --image S1A_20200813.tif
```

| Option | Meaning |
|---|---|
| `--query` | The question. Required. |
| `--image` | GeoTIFF, PNG or JPEG. Required; give it twice for a pair. |
| `--date` | `YYYY-MM-DD`, once per image and in the same order. Needed only if the file names contain no date. |
| `--task` | `vqa`, `grounding`, `change_vqa` or `fusion`. Skips the router. |
| `--llm` | `hf`, `openai_compatible` or `null`. Overrides `llm.backend`. |
| `--json` | Print the full result instead of the final text. |
| `--config` | Another configuration file. Default `config.yaml`. |

**3. Or use it from Python.** Models are loaded once, so this is the better way to ask many questions.

<!-- tested: api -->
```python
from satquery.config import load_config
from satquery.pipeline import Pipeline

pipeline = Pipeline.from_config(load_config("config.yaml"))
result = pipeline.answer("What changed?", ["S1A_20200801.tif", "S1A_20200813.tif"])
print(result["final"])
```

**Using a local LLM server.** Ollama, vLLM and the llama.cpp server all work. Set
`llm.backend: openai_compatible`, and put the address and model name of your server in
`llm.openai_compatible`.

## Tasks

| Task | Images | Parsed result |
|---|---|---|
| `vqa` | 1 or 2 | `answer` |
| `grounding` | 1 | `objects`: a list of regions |
| `change_vqa` | 2 of the same sensor | `changed` (true, false or null), `answer`, `regions` |
| `fusion` | 1 SAR and 1 optical | `answer`, `views_used` (`sar`, `optical`) |

The router asks these questions in order, and the first "yes" decides. Each decision is logged with its
reason and its `method`, shown under each task.

```mermaid
flowchart TD
    start(["query + images"]) --> override{"task passed?"}
    override -- yes --> t1["that task<br/><code>override</code>"]
    override -- no --> dates{"two different dates?"}
    dates -- yes --> t2["change_vqa<br/><code>rule</code>"]
    dates -- no --> mixed{"SAR and optical,<br/>same or unknown date?"}
    mixed -- yes --> t3["fusion<br/><code>rule</code>"]
    mixed -- no --> where{"location wording?<br/>where, locate, find, show,<br/>mark, outline, box, which part"}
    where -- yes --> t4["grounding<br/><code>rule</code>"]
    where -- no --> fallback{"router.llm_fallback on?"}
    fallback -- no --> t5["vqa<br/><code>default</code>"]
    fallback -- yes --> t6["the LLM's choice<br/><code>llm</code>"]
```

If the LLM's reply is not exactly one usable label, the task is `vqa` with the method `llm_invalid`.
Three cases to know about:

- "What does this image show?" is treated as a description, not as location wording.
- SAR and optical images from different days go to `change_vqa`, which rejects mixed sensors. If the
  days are close enough for your purpose, raise `router.same_date_tolerance_days`.
- Two images of one sensor without dates are not recognised as a pair. Use `--date` or
  `--task change_vqa`; without dates, the first image is taken as "before".

## Output

`Pipeline.answer` returns a dictionary, and `--json` prints it. This is a shortened example for a
synthetic flood, with a hand-written VLM reply:

```json
{
  "query": "What changed?",
  "route": {"task": "change_vqa", "reason": "two acquisition dates: 2020-08-01 and 2020-08-13", "method": "rule"},
  "adapter": "change_vqa",
  "images": [{"source": "S1A_20200801.tif", "sensor": "sentinel1", "date": "2020-08-01", "crs": "EPSG:32645", "size_px": [200, 200], "history": []}],
  "render_settings": [{"view": "dual_pol", "channels": ["VV", "VH", "VV-VH"], "stretch": "joint", "ranges": [[-23.7, -6.8], [-30.8, -13.8], [0.5, 13.5]], "lee_filter": false, "lee_window": null, "lee_looks": null}],
  "raw": "{\"changed\": true, \"answer\": \"The east is flooded.\", \"regions\": [[600, 0, 1000, 1000]]}",
  "parsed": {"parsed": true, "parse_method": "json", "...": "as in verified, without measurements"},
  "verified": {
    "parsed": true,
    "raw": "...",
    "parse_method": "json",
    "notes": [],
    "status": "unchecked",
    "changed": true,
    "answer": "The east is flooded.",
    "regions": [
      {
        "label": "changed area",
        "box_1000": [600, 0, 1000, 1000],
        "box_px": [120.0, 0.0, 200.0, 200.0],
        "box_geo": [501200.0, 2498000.0, 502000.0, 2500000.0],
        "kind": "box",
        "measurements": {
          "scenes": [
            {"sensor": "sentinel1", "date": "2020-08-01", "valid_fraction": 1.0, "VV_db_mean": -10.5, "VV_db_std": 2.2, "VH_db_mean": -17.5, "VH_db_std": 2.2},
            {"sensor": "sentinel1", "date": "2020-08-13", "valid_fraction": 1.0, "VV_db_mean": -20.5, "VV_db_std": 2.2, "VH_db_mean": -27.5, "VH_db_std": 2.2}
          ],
          "measurable": true,
          "change_after_minus_before": {"VV_db": -10.0, "VH_db": -10.0}
        },
        "status": "unchecked"
      }
    ]
  },
  "final": "The answer written by the text LLM."
}
```

| Key | Meaning |
|---|---|
| `adapter` | The adapter that answered, or `null` if the base model did because the task has none. |
| `images` | The scenes in the order the VLM saw them: earlier date first, SAR before optical. `history` lists every conversion and resampling. |
| `render_settings` | One entry per image. With the scene, this is enough to draw the same picture again. |
| `raw` | The exact VLM text. For a tiled scene, the text of each chip after a line with its position. |
| `parse_method` | `json`; `regex` if boxes were recovered from broken output; `none` if nothing was usable. `parsed` is false only for `none`. |
| `notes` | What the parser dropped or could not read. |
| `box_1000` | The box as the VLM gave it: 0–1000, relative to the **chip** it saw. |
| `box_px` | `[x0, y0, x1, y1]` in pixels of the **full** first image. |
| `box_geo` | `[xmin, ymin, xmax, ymax]` in the CRS of the first image, or `null` without a CRS. |
| `kind` | `box`, or `point` if the model gave a point (stored as a box of zero size). |
| `measurements` | Statistics inside the box: `VV_db` and `VH_db` (mean and standard deviation), `NDVI` and `NDWI` (mean). `measurable` is false if there was nothing to measure, as for PNG files. |

The parser never raises an error on model output. The text LLM receives the verified result without
`raw`, so it cannot mistake unparsed model text for a fact.

## Input images

| Format | Requirement |
|---|---|
| Sentinel-1 GeoTIFF | **Calibrated** backscatter (sigma0 or gamma0), VV and/or VH, linear or dB |
| Sentinel-2 L2A GeoTIFF | Digital numbers or reflectance |
| RGB GeoTIFF, PNG, JPEG | 8-bit colour. Regions are found but cannot be measured |

Raw `.SAFE` folders and `.jp2` files are not read; export a GeoTIFF first.

**Bands** are identified by the band descriptions in the file (`VV`, `Sigma0_VV_db`, `B04`, `B8A`, ...).
If a file has none, set `io.s1_band_names` or `io.s2_band_names`. The default views need B2, B3 and B4;
NDVI needs B4 and B8; NDWI needs B3 and B8.

**Dates** come from the first `YYYYMMDD` or `YYYY-MM-DD` in the file name, unless you give `--date`.

**Sentinel-1 units** are detected: mostly negative values are dB, small positive values are linear and
are converted to dB. Large positive values look like uncalibrated digital numbers and raise an error.
Calibrate those first, for example in SNAP.

**Sentinel-2 offset.** Reflectance is `(DN + BOA_ADD_OFFSET) / 10000`. The offset is read from the
GeoTIFF tags, then from an `MTD_MSIL2A*.xml` file in the same folder, then from `io.s2_boa_offset`.

> **Check this for your product.** The default of `-1000` is right for processing baseline 04.00 and
> later (from 25 January 2022). Set `io.s2_boa_offset: 0` for older products, and for products where
> the offset was already applied, such as the "harmonized" Sentinel-2 collection in Google Earth
> Engine. `history` in the output shows which offset was used and where it came from.

**Pairs** are put on one pixel grid. If the grids differ, the second image is resampled (bilinear) to
the first, and this is recorded in `history`. SAR is resampled in linear power, not in dB.

**Nodata** pixels are masked, drawn in black, and ignored in all measurements.

**Large scenes** are cut into chips of `tiling.chip_size` pixels, and the VLM is asked about each one.
Boxes are mapped back to the full scene, and duplicates from overlapping chips are merged. If the chips
give different answers, they are joined with the position of each chip.

## Rendering

The VLM sees an 8-bit RGB picture; measurements always use the calibrated data.

| View | Red, green, blue | Good for |
|---|---|---|
| `dual_pol` (SAR default) | VV, VH, VV−VH in dB | land cover and water |
| `vv_gray` | VV | water, buildings; used if there is no VH |
| `true_color` (optical default) | B4, B3, B2 | natural look |
| `nir_false_color` | B8, B4, B3 | vegetation |
| `swir` | B12, B8A, B4 | moisture, burnt areas |
| `ndvi`, `ndwi` | one index in grey | vegetation, open water |

The **stretch** decides which values become black and white:

| Stretch | Range | Use it for |
|---|---|---|
| `joint` (default) | 2nd–98th percentile of **both** images together | change between two dates |
| `fixed` | `render.fixed_windows` | the same colours across a whole dataset |
| `separate` | 2nd–98th percentile of **each** image | best contrast in single images |

Avoid `separate` for change questions. When part of the second image floods, the percentiles move, and
land that did not change gets a different brightness. The model can then report change where there is
none. `tests/test_render.py` demonstrates this effect.

The Lee speckle filter (`render.lee_filter`, off by default) changes only the picture.

## Configuration

Everything is set in [`config.yaml`](config.yaml), where each value has a comment. The ones you are
most likely to change:

| Key | When to change it |
|---|---|
| `vlm.backbone` | `lfm2_5_vl_3b` for the other VLM. Adapters belong to one backbone, so also change `adapters.dir`. |
| `vlm.dtype` | `float16` for a T4, `bfloat16` for newer GPUs, `float32` for a CPU. |
| `vlm.enable_thinking` | `true` lets LFM3-VL reason first. Also raise `vlm.max_new_tokens`. |
| `llm.backend` | `hf`, `openai_compatible` or `"null"`. |
| `llm.hf.device` | `cuda:0` to share one large GPU with the VLM. |
| `render.stretch`, `render.sar_view`, `render.optical_view` | To change what the VLM sees. |
| `adapters.enabled` | `false` to always use the base model, for example as a baseline. |

Use the same `render` and `tiling` settings for training and inference.

## Adapters

```bash
uv run python scripts/init_adapters.py --list    # show the layers and which ones get LoRA
uv run python scripts/init_adapters.py           # save four untrained adapters to adapters/<task>/
```

The base model is loaded once, and the pipeline switches to the adapter of the routed task. A task
without a folder in `adapters/` is answered by the base model, with a warning. An adapter made for another backbone
is refused.

Target layers are found by inspecting the loaded model, not from a fixed list of names. The default is
the attention and MLP layers of the language model plus the vision-language projector: 118 layers and
13.8 million trainable parameters for LFM3-VL-2B (0.7%). `adapters.include_vision` adds the vision
encoder. `adapters.include_short_conv` adds the language model's convolution layers, which Liquid's own
notebook also trains.

`adapters/` and `checkpoints/` are in `.gitignore`. Back up trained adapters yourself.

## Training data

**Public data.** `prepare_data.py` builds `train.jsonl`, `val.jsonl` and `images/` for `grounding` and `vqa`:

```bash
uv run python scripts/prepare_data.py --output data
```

| Option | Dataset | Gives | Licence |
|---|---|---|---|
| `--dior` | [DIOR-RSVG](https://github.com/ZhanYang-nwpu/RSVG-pytorch): aerial photos, objects such as ships and bridges | `grounding` | CC BY-NC 4.0, **non-commercial only** |
| `--vrsbench` | [VRSBench](https://huggingface.co/datasets/xiang709/VRSBench): aerial photos, objects and questions | `grounding`, `vqa` | Unclear: its page names both CC BY 4.0 and CC BY-NC 4.0 |
| `--bigearthnet` | [BigEarthNet.txt](https://huggingface.co/datasets/BIFOLD-BigEarthNetv2-0/BigEarthNet.txt) with [Sentinel-2 pictures](https://huggingface.co/datasets/timm/bigearthnet-v2-rgb): land cover | `grounding`, `vqa` | CC BY 4.0 (text), CDLA-Permissive 1.0 (pictures) |

Each option is a number of pictures, 1000 by default; 0 leaves the dataset out. 10% of them go to `val.jsonl`. A
picture gives at most two rows per task, and a quarter of the pictures also a request for something that is not there
(target `{"objects": []}`). The script downloads about 0.5 GB of annotations and only the pictures it needs.

**Which photos go where.** No photo is in two files. VRSBench contains DIOR photos, so both datasets are divided by the
number of the original photo. BigEarthNet keeps its official division, which separates regions.

- Without `--official-splits`, DIOR and VRSBench photos are divided by a hash of their number. This is how the v1
  adapter was trained. Do not report scores on the authors' test sets after training on this data.
- With `--official-splits`, the script also writes `test.jsonl` from the authors' test sets (`--test` pictures per
  dataset, 200 by default): DIOR-RSVG's `test.txt`, VRSBench's `Annotations_val.zip` and BigEarthNet's test split.
  DIOR-RSVG divides sentences, not photos: 4,206 of its 6,102 test photos also have training sentences. So every photo
  with a test sentence, or with a crop in VRSBench's test set, is a test photo, and its training and validation
  sentences are left out. Validation photos lose their training sentences in the same way. `test.jsonl` holds
  official test sentences only, but `train.jsonl` is smaller than the official training set: **say so when you
  report scores.**
- `--official-splits` also writes `test_unseen_by_v1.jsonl`: the test rows whose photo v1 cannot have trained on
  (BigEarthNet test patches, VRSBench's DOTA photos, and DIOR photos that the hash put in validation). Compare v1
  with a later adapter only on these rows.

**"Nothing there" requests.** For BigEarthNet, a request names a land-cover class that the patch does not have. For
DIOR and VRSBench, it is a real sentence from another photo of the same split, about a class that neither dataset
annotates in this photo. Annotations miss objects, so classes that often come together are never asked for as
missing when one of them is annotated (airport and airplane, harbor and ship, the sports fields, ...), and vehicles,
which are everywhere, never are. `RELATED` in the script lists the groups.
- The labels are not perfect. Some VRSBench sentences name the wrong side of the picture, and BigEarthNet boxes follow
  a land-cover map, not the visible edges.
- There is no radar, and BigEarthNet's colours are stretched differently from `render.stretch: joint`. Add your own
  Sentinel images, as shown below, for the best results on them.
- The DIOR-RSVG files come from a copy on Hugging Face, because the authors' own copy is on Google Drive.

**The format.** Training data is a JSONL file: one JSON object per line. One file can hold all four tasks;
`train_lora.py` uses only the rows of its task.

<!-- tested: training-row -->
```json
{
  "images": ["images/0001.png"],
  "task": "grounding",
  "prompt": "Image: Sentinel-2 optical image in true colour, 2024-05-01.\nRequest: the ship in the harbour\nLocate every object or area that matches the request. Answer with JSON only, no other text:\n{\"objects\": [{\"label\": \"<short name>\", \"bbox_2d\": [xmin, ymin, xmax, ymax]}]}\nCoordinates are integers from 0 to 1000, relative to the image width and height. Use {\"objects\": []} if nothing matches.",
  "target": {"objects": [{"label": "ship", "bbox_2d": [412, 300, 455, 371]}]}
}
```

The example is spread over several lines to be readable; in the file, each row must be on one line.

| Key | Meaning |
|---|---|
| `images` | Paths of rendered PNG or JPEG files, relative to the JSONL file. Same order as at inference: before, after; or SAR, optical. |
| `task` | `vqa`, `grounding`, `change_vqa` or `fusion`. |
| `prompt` | The text after the images, used exactly as written. Create it with `build_prompt`, so that training and inference match. Do not add the `Media-1` image labels yourself: they are inserted for you. |
| `target` | The JSON object the model should answer with. |

Targets per task, with boxes as integers from 0 to 1000 relative to the image that is shown:

<!-- tested: targets -->
```json
{
  "vqa": {"answer": "rice fields"},
  "grounding": {"objects": [{"label": "ship", "bbox_2d": [412, 300, 455, 371]}]},
  "change_vqa": {"changed": true, "answer": "The fields in the east are flooded.", "regions": [[600, 0, 1000, 1000]]},
  "fusion": {"answer": "flooded rice", "views_used": ["sar", "optical"]}
}
```

Include negative examples, such as `{"objects": []}` and `{"changed": false, "answer": "No change.", "regions": []}`.
Otherwise the model learns that there is always something to find.

This script writes training rows with the functions the pipeline itself uses, so pictures and prompts are
the same as at inference. It is for one labelled flood; loop over your own samples.

<!-- tested: make-data -->
```python
import json
from pathlib import Path

from satquery.config import load_config
from satquery.io import box_px_to_1000, crop, read_scene, tile_windows
from satquery.pipeline import choose_render_settings, prepare_scenes
from satquery.render import render
from satquery.tasks import build_prompt, describe_view

cfg = load_config("config.yaml")
task, query = "change_vqa", "Which areas were flooded?"
files = ["S1A_20200801.tif", "S1A_20200813.tif"]
flood_px = (120, 0, 200, 200)  # your label: x0, y0, x1, y1 in pixels of the first image

scenes, roles = prepare_scenes(task, [read_scene(f, cfg["io"]) for f in files])
settings = choose_render_settings(scenes, cfg["render"])

out = Path("data")
(out / "images").mkdir(parents=True, exist_ok=True)
with open(out / "train.jsonl", "a", encoding="utf-8") as jsonl:
    for n, window in enumerate(tile_windows(scenes[0].height, scenes[0].width, cfg["tiling"]["chip_size"])):
        views = [render(crop(s, window), chosen) for s, chosen in zip(scenes, settings)]
        names = [f"images/flood1_chip{n}_{i}.png" for i in range(len(views))]
        for view, name in zip(views, names):
            view.image.save(out / name)
        x0, y0, x1, y1 = box_px_to_1000(flood_px, window)
        visible = x0 < x1 and y0 < y1  # false if this chip does not contain the flood
        target = {
            "changed": visible,
            "answer": "Part of the area is flooded." if visible else "No flooding.",
            "regions": [[x0, y0, x1, y1]] if visible else [],
        }
        prompt = build_prompt(task, query, [describe_view(v, role) for v, role in zip(views, roles)])
        jsonl.write(json.dumps({"images": names, "task": task, "prompt": prompt, "target": target}) + "\n")
```

`train_lora.py` checks every row before it loads the model. It stops with the line number if a key or image is
missing, the number of images is wrong, or the pipeline's parser cannot read the target.

## Training on Kaggle

`train_lora.py` trains the adapter of **one** task with TRL. It is written for two T4 GPUs (16 GB each):
fp16, because the T4 has no bf16 support; activation checkpointing; and one process with its own copy of the model per GPU.
The learning rate, schedule and LoRA values follow Liquid's
[LFM3-VL notebook](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_vl_sft_with_trl.ipynb).

1. Create a notebook. In the settings, choose the accelerator **GPU T4 x2** and turn **Internet** on.
2. If you have your own training data, add the images and JSONL files as a Kaggle dataset. For public data, see step 4.
3. Install, then check the environment. You should see Python 3.11 or newer, `True` and `2`.

   ```text
   !git clone https://github.com/TrioResearchers/Satquery
   %cd Satquery
   !pip install -q uv
   !uv pip install -q --system -e . --group dev
   !uv pip uninstall -q --system torchao
   !python -c "import sys, torch; print(sys.version, torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
   !python -m pytest -q
   ```

   `--system` installs into Kaggle's own Python and keeps the PyTorch that is already there, which matches
   Kaggle's GPU driver. So on Kaggle, run `python` and `torchrun` directly. Do not use `uv sync` or `uv run` there:
   they create a separate environment and download another PyTorch.

   Kaggle comes with `torchao` 0.10, and PEFT refuses to create LoRA adapters while a version older than 0.16 is
   installed. This project does not use it, so it is removed. Do not go on to training if a test fails.

4. Check the model, build the public training data, then train one task. For your own data, leave out `prepare_data.py`
   and use the path that the notebook's sidebar shows, such as `/kaggle/input/my-dataset/train.jsonl`:

   ```text
   !python scripts/smoke_test.py
   !python scripts/prepare_data.py --output /kaggle/working/data
   !torchrun --nproc_per_node 2 scripts/train_lora.py --task grounding --train /kaggle/working/data/train.jsonl --eval /kaggle/working/data/val.jsonl
   ```

5. Repeat the last command for the other tasks; the public data has rows for `grounding` and `vqa`. Each adapter is saved to `adapters/<task>/`, replacing the untrained one.
   Download them before the session ends:

   ```text
   !zip -r /kaggle/working/adapters.zip adapters
   ```

6. Ask questions with both models, the VLM on `cuda:0` and Gemma in 4-bit on `cuda:1`. This is the default
   configuration:

   ```text
   !python -m satquery ask --query "What changed?" --image before_20200801.tif --image after_20200813.tif
   ```

| Option of `train_lora.py` | Meaning |
|---|---|
| `--task` | The task to train. Required. |
| `--train` | Training JSONL. Required. |
| `--eval` | Validation JSONL. The loss is reported after each epoch. |
| `--output` | Adapter folder. Default `adapters/<task>`. |
| `--checkpoints` | Folder for checkpoints. Default `checkpoints/<task>`. |
| `--resume` | Continue from the last checkpoint. |
| `--config` | Another configuration file. |

The other settings are in the `training` section of `config.yaml`. With the defaults, one update uses
1 example × 8 accumulation steps × 2 GPUs = 16 examples.

**If something goes wrong**

| Symptom | Try |
|---|---|
| Out of memory in training | Lower `tiling.chip_size` and render the data again. `batch_size` is already 1. |
| Loss is `nan` | Lower `training.learning_rate`. fp16 overflows more easily than bf16. |
| Gemma's answer is empty or nonsense | Set `llm.hf.dtype: float32`. Gemma was released in bf16, and its fp16 behaviour on a T4 is untested here. If that runs out of memory, use `openai_compatible` or `"null"`. |
| `Found an incompatible version of torchao` | Run `!uv pip uninstall --system torchao`, then restart the notebook. |
| `this GPU has no bf16 support` | Set `vlm.dtype: float16`. |

## Comparing backbones

`compare_backbones.py` asks both base models to find the same objects and scores the first box of each answer.
You provide the samples, one per line:

<!-- tested: compare -->
```json
{"image": "images/0001.png", "expression": "the red ship near the pier", "box": [211, 154, 233, 190]}
```

`image` is a PNG or JPEG path relative to the JSONL file. `box` is `[x0, y0, x1, y1]` in pixels; add
`--box-scale 1000` if yours are on a 0–1000 scale.

```bash
uv run python scripts/compare_backbones.py --samples val.jsonl --limit 200 --output compare.json
```

| Column | Meaning |
|---|---|
| `parse_rate` | Share of answers from which a box, a point or a valid "nothing found" could be read |
| `valid_json_rate` | Share that was correct JSON, without repair |
| `accuracy_at_iou_0.5` | Share whose first box overlaps the true box with IoU ≥ 0.5. Points and missing boxes count as wrong |
| `mean_iou` | Mean IoU, with 0 for a missing box |

`compare.json` also holds every raw answer, so you can see why a sample failed.

## Evaluating an adapter

`eval_adapter.py` scores a trained `grounding` adapter against the base model on held-out rows. It loads the
model once and answers every row twice, with the adapter off and on, using the exact prompt of the row and
greedy decoding. So the adapter is the only difference between the two columns.

```bash
uv run python scripts/eval_adapter.py --rows data/val.jsonl --adapters adapters --output eval_grounding.json
```

`--rows` is a JSONL file in the training format, normally `test.jsonl` from `prepare_data.py --official-splits`
(or `val.jsonl`). Its photos are never in `train.jsonl`. `--limit N` uses only the first N rows. Boxes are compared
on the 0–1000 scale of the shown image.

| Column | Meaning |
|---|---|
| `parse_rate`, `valid_json_rate` | As in `compare_backbones.py` |
| `acc@0.5` | Rows with objects: share whose first box has IoU ≥ 0.5 with some true box |
| `mean_best_iou` | Rows with objects: IoU of the first box with its best true box, 0 for a missing box |
| `recall@0.5`, `precision@0.5` | Rows with objects: all boxes matched one to one at IoU ≥ 0.5 |
| `negative_accuracy` | Rows whose target is `{"objects": []}`: share where the model also finds nothing |

The JSON file also has the scores per source (`dior`, `vrsbench`, `ben`, from the image names) and every raw
answer of both settings.

## Tests

```bash
uv run pytest
```

The tests need no GPU and download nothing. They use synthetic scenes, a mock VLM, and tiny random copies of
both VLM architectures. `tests/test_readme.py` runs the examples in this file.

Two tests need a CUDA GPU **and** the VLM weights in the Hugging Face cache; otherwise they are skipped. With greedy
decoding, they check that each untrained adapter gives exactly the same output as the base model, and that
generation gives the same text with and without its cache:

```bash
uv run python scripts/smoke_test.py       # downloads the weights
uv run pytest -m gpu
```

## Code map

| File | Content |
|---|---|
| `satquery/io.py` | `Scene`, readers, calibration, alignment, tiling, box coordinates |
| `satquery/render.py` | Views, stretches, Lee filter |
| `satquery/tasks.py` | Prompts, parsers, result types, merging of chips |
| `satquery/router.py` | `route(query, inputs) -> RouteDecision` |
| `satquery/vlm.py` | `VLM.ask(images, prompt) -> str` for both backbones |
| `satquery/adapters.py` | LoRA target selection, creating, loading and switching |
| `satquery/verify.py` | `verify(result, scene) -> result` |
| `satquery/llm.py` | Text LLM backends and their system prompt |
| `satquery/pipeline.py` | `Pipeline.answer(query, inputs, task=None) -> dict` |
| `satquery/data.py` | Reading and checking the training JSONL |
| `scripts/` | `smoke_test.py`, `init_adapters.py`, `prepare_data.py`, `train_lora.py`, `compare_backbones.py`, `eval_adapter.py` |

**Adding the conformal gate.** Regions already carry their measurements. Set `status` in `satquery/verify.py`
to something other than `"unchecked"`, and describe the new values in `SYSTEM_PROMPT` in `satquery/llm.py`.

**Adding a backbone.** Add an entry to `backbones` in `config.yaml`. It must load with `AutoModelForImageTextToText`
and write boxes on a 0–1000 scale. Check the chosen layers with `init_adapters.py --list`.

## Limitations

- Regions are measured, not judged. Until the conformal gate exists, read every region as a claim by the model.
- The model cards of both VLMs do not mention radar or satellite training data. Measure the base model on your
  images before you rely on it, and expect SAR to need fine-tuning.
- Chips are answered one at a time, so questions about the whole scene, such as counting, are not reliable on tiled scenes.
- The text LLM is told to use only the verified JSON. This is an instruction, not a guarantee.
- `trust_remote_code` is on for the processor of LFM3-VL-2B, so Python code from that Hugging Face repository
  runs on your machine. `config.yaml` pins the exact revision. The model itself always uses the class in
  Transformers: with `transformers` 5.24.1, the model code in the repository writes garbage after the first token.
- `transformers`, `trl`, `peft`, `accelerate`, `datasets` and `bitsandbytes` are pinned, because the code was
  checked against these versions. `uv.lock` fixes all other packages too, but the Kaggle install does not use it.
  Run the tests after changing versions.

## Licences

The code is under the [GNU GPL v3](LICENSE). The models have their own terms: the
[LFM Open License](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/main/LICENSE) for both LFM models, and
[Apache 2.0](https://ai.google.dev/gemma/docs/gemma_4_license) for Gemma 4. Read them before you publish trained adapters.
