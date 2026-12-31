"""Compare the fusion runs of eval_adapter.py question by question.

    python scripts/compare_fusion.py --fusion eval_fusion.json --optical eval_optical.json \
        --radar eval_radar.json --wrong-radar eval_wrong_radar.json

Each file comes from the same split of prepare_fusion_data.py, so line n is the same question everywhere.
A difference counts as real only if its 95% interval does not contain 0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def read_correct(path: Path, setting: str = "adapter") -> tuple[list[tuple[str, str]], np.ndarray]:
    records: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))["records"][setting]
    return [(r["question"], r["target"]) for r in records], np.array([r["correct"] for r in records], dtype=float)


def difference(a: np.ndarray, b: np.ndarray, draws: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    """Mean of a - b in points, with a 95% interval from resampling the questions."""
    gap = 100 * (a - b)
    picks = np.random.default_rng(seed).integers(0, len(gap), (draws, len(gap)))
    low, high = np.percentile(gap[picks].mean(axis=1), [2.5, 97.5])
    return float(gap.mean()), float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("fusion", "optical", "radar", "wrong-radar"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()

    questions, fusion = read_correct(args.fusion)
    runs = {"fusion adapter": fusion}
    for name, path, setting in (
        ("base model, both pictures", args.fusion, "base"),
        ("optical-only adapter", args.optical, "adapter"),
        ("radar-only adapter", args.radar, "adapter"),
        ("fusion adapter, wrong radar", args.wrong_radar, "adapter"),
    ):
        other, correct = read_correct(path, setting)
        if other != questions:
            raise SystemExit(f"{path} does not have the same questions in the same order as {args.fusion}")
        runs[name] = correct
    print(f"{len(questions)} questions\n{'run':30}{'accuracy':>10}{'fusion minus this (points, 95% interval)':>44}")
    for name, correct in runs.items():
        gap = "" if name == "fusion adapter" else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*difference(fusion, correct))
        print(f"{name:30}{100 * correct.mean():>9.1f}%{gap:>44}")


if __name__ == "__main__":
    main()
