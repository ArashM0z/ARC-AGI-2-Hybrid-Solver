"""DSL primitives on a NumPy grid."""

from __future__ import annotations

import numpy as np


def rotate(grid: np.ndarray, k: int) -> np.ndarray:
    return np.rot90(grid, k=k)


def reflect(grid: np.ndarray, axis: int) -> np.ndarray:
    return np.flip(grid, axis=axis)


def palette_swap(grid: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    out = grid.copy()
    for s, d in mapping.items():
        out[grid == s] = d
    return out
