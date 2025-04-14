"""CLI: arc-solve <task.json>."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from arc.io import load_task, task_train_pairs
from arc.search import search_program


def _grid_to_list(grid: np.ndarray) -> list[list[int]]:
    return grid.astype(int).tolist()


def solve_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("task", type=Path, help="path to an ARC task JSON file")
    p.add_argument("--max-depth", type=int, default=3)
    p.add_argument("--beam", type=int, default=16)
    p.add_argument("--out", type=Path, default=Path("prediction.json"))
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    task = load_task(args.task)
    train = task_train_pairs(task)
    program = search_program(train, max_depth=args.max_depth, beam=args.beam)
    if program is None:
        logging.warning("no DSL program found within depth %d", args.max_depth)
        program_repr = None
        predictions = [_grid_to_list(p["input"]) for p in task["test"]]
    else:
        logging.info("found program: %s", program)
        program_repr = str(program)
        predictions = [_grid_to_list(program.apply(p["input"]))
                       for p in task["test"]]

    args.out.write_text(json.dumps({
        "program": program_repr,
        "predictions": predictions,
    }, indent=2))
    print(json.dumps({"program": program_repr}, indent=2))
    return 0
