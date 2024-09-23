"""Beam search over DSL programs that map every train input to its output."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from arc.dsl.registry import PRIMITIVES, apply, enumerate_args


@dataclass(frozen=True)
class Step:
    name: str
    kwargs: tuple[tuple[str, object], ...]

    def as_dict(self) -> dict:
        return dict(self.kwargs)


@dataclass
class Program:
    steps: list[Step] = field(default_factory=list)

    def apply(self, grid: np.ndarray) -> np.ndarray:
        out = grid
        for step in self.steps:
            out = apply(step.name, out, **step.as_dict())
        return out

    def __str__(self) -> str:
        return " | ".join(
            f"{s.name}({', '.join(f'{k}={v!r}' for k, v in s.kwargs)})"
            for s in self.steps
        )


def _fits(program: Program, train: Sequence[tuple[np.ndarray, np.ndarray]]
          ) -> bool:
    try:
        for inp, expected in train:
            out = program.apply(inp)
            if out.shape != expected.shape:
                return False
            if not np.array_equal(out, expected):
                return False
    except Exception:
        return False
    return True


def _score(program: Program, train: Sequence[tuple[np.ndarray, np.ndarray]]
           ) -> float:
    """Fraction of cells that match (averaged over train pairs)."""
    total = 0.0
    n = 0
    for inp, expected in train:
        try:
            out = program.apply(inp)
            if out.shape == expected.shape:
                total += float((out == expected).mean())
            else:
                total += 0.0
        except Exception:
            return -1.0
        n += 1
    return total / max(n, 1)


def search_program(
    train: Sequence[tuple[np.ndarray, np.ndarray]],
    max_depth: int = 3,
    beam: int = 16,
) -> Program | None:
    """Iterative-deepening beam search.

    Returns the shortest program (in terms of number of steps) that exactly
    reproduces every train pair, or ``None`` if no program of depth ≤
    ``max_depth`` was found.
    """
    grids_in = [inp for inp, _ in train]
    empty = Program()
    if _fits(empty, train):
        return empty
    frontier: list[tuple[float, Program]] = [(_score(empty, train), empty)]
    for _ in range(max_depth):
        children: list[tuple[float, Program]] = []
        for _, prog in frontier:
            for name in PRIMITIVES:
                for kwargs in enumerate_args(name, grids_in):
                    new = Program(steps=prog.steps + [
                        Step(name=name, kwargs=tuple(kwargs.items())),
                    ])
                    if _fits(new, train):
                        return new
                    children.append((_score(new, train), new))
        children.sort(key=lambda x: x[0], reverse=True)
        frontier = children[:beam]
    return None
