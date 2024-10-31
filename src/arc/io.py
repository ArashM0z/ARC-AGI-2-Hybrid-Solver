"""Read ARC task JSON files (matching the kaggle 'arc-prize-2024' format)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_task(path: str | Path) -> dict:
    """Load a single task JSON, returning the standard ARC dict structure.

    Returns ``{"train": [{"input": np.ndarray, "output": np.ndarray}, ...],
    "test": [...]}`` with grids materialised as int8 NumPy arrays.
    """
    with open(path) as fh:
        raw = json.load(fh)
    out = {"train": [], "test": []}
    for split in ("train", "test"):
        for pair in raw.get(split, []):
            out[split].append({
                "input": np.asarray(pair["input"], dtype=np.int8),
                "output": np.asarray(pair.get("output", []), dtype=np.int8)
                          if pair.get("output") is not None else None,
            })
    return out


def task_train_pairs(task: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(p["input"], p["output"]) for p in task["train"]]
