"""Command line: uv run python -m satquery ask --query "..." --image a.tif [--image b.tif]"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys

from satquery import TASKS
from satquery.config import load_config
from satquery.io import read_scene
from satquery.pipeline import Pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="satquery", description="Ask questions about satellite images.")
    ask = parser.add_subparsers(dest="command", required=True).add_parser("ask", help="answer one question")
    ask.add_argument("--query", required=True)
    ask.add_argument("--image", required=True, action="append", help="GeoTIFF, PNG or JPEG; give it twice for a pair")
    ask.add_argument(
        "--date", action="append", type=dt.date.fromisoformat, help="YYYY-MM-DD per image, if the file name has no date"
    )
    ask.add_argument("--task", choices=TASKS, help="skip the router")
    ask.add_argument("--config", default="config.yaml")
    ask.add_argument("--llm", choices=("hf", "openai_compatible", "null"), help="override llm.backend")
    ask.add_argument("--json", action="store_true", help="print the full result instead of the final text")
    return parser


def main(argv: list[str] | None = None, pipeline: Pipeline | None = None) -> int:
    """Run the command. Tests pass a `pipeline` with mock models."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.date and len(args.date) != len(args.image):
        parser.error("give --date once per --image, in the same order")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    cfg = load_config(args.config)
    if args.llm:
        cfg["llm"]["backend"] = args.llm
    scenes = [read_scene(p, cfg["io"], d) for p, d in zip(args.image, args.date or [None] * len(args.image))]
    result = (pipeline or Pipeline.from_config(cfg)).answer(args.query, scenes, args.task)
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else result["final"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
