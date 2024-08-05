"""Argument enumeration for the DSL primitives, used by the search loop."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from arc.dsl import primitives as P


def _rotate_args() -> Iterable[dict]:
    for k in (1, 2, 3):
        yield {"k": k}


def _reflect_args() -> Iterable[dict]:
    for axis in (0, 1):
        yield {"axis": axis}


def _translate_args() -> Iterable[dict]:
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            yield {"dy": dy, "dx": dx}


def _scale_args() -> Iterable[dict]:
    for factor in (2, 3):
        yield {"factor": factor}


def _palette_swap_args(grids: list[np.ndarray]) -> Iterable[dict]:
    colours = sorted({int(c) for g in grids for c in np.unique(g)})
    for a in colours:
        for b in colours:
            if a != b:
                yield {"mapping": {a: b}}


PRIMITIVES: dict[str, callable] = {
    "rotate": P.rotate,
    "reflect": P.reflect,
    "translate": P.translate,
    "scale": P.scale,
    "palette_swap": P.palette_swap,
    "crop_bbox": P.crop_bbox,
}


def enumerate_args(name: str,
                   grids: list[np.ndarray]) -> Iterable[dict]:
    if name == "rotate":
        return list(_rotate_args())
    if name == "reflect":
        return list(_reflect_args())
    if name == "translate":
        return list(_translate_args())
    if name == "scale":
        return list(_scale_args())
    if name == "palette_swap":
        return list(_palette_swap_args(grids))
    if name == "crop_bbox":
        return [{"bg": 0}]
    raise KeyError(f"unknown primitive: {name}")


def apply(name: str, grid: np.ndarray, **kwargs) -> np.ndarray:
    return PRIMITIVES[name](grid, **kwargs)
