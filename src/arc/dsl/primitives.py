"""DSL primitives on a NumPy grid.

All primitives take and return a 2-D ``np.ndarray`` of dtype ``int8`` (or
compatible). The set is deliberately small to keep the search space
tractable while remaining expressive for many ARC tasks.
"""
from __future__ import annotations

import numpy as np


def rotate(grid: np.ndarray, k: int) -> np.ndarray:
    return np.rot90(grid, k=k % 4)


def reflect(grid: np.ndarray, axis: int) -> np.ndarray:
    return np.flip(grid, axis=axis)


def palette_swap(grid: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    out = grid.copy()
    for s, d in mapping.items():
        out[grid == s] = d
    return out


def translate(grid: np.ndarray, dy: int, dx: int,
              fill: int = 0) -> np.ndarray:
    out = np.full_like(grid, fill_value=fill)
    H, W = grid.shape
    src_y_start = max(0, -dy)
    src_y_end = min(H, H - dy)
    src_x_start = max(0, -dx)
    src_x_end = min(W, W - dx)
    if src_y_start >= src_y_end or src_x_start >= src_x_end:
        return out
    dst_y_start = src_y_start + dy
    dst_x_start = src_x_start + dx
    out[dst_y_start: dst_y_start + (src_y_end - src_y_start),
        dst_x_start: dst_x_start + (src_x_end - src_x_start)] = \
        grid[src_y_start:src_y_end, src_x_start:src_x_end]
    return out


def scale(grid: np.ndarray, factor: int) -> np.ndarray:
    if factor < 1:
        raise ValueError("factor must be >= 1")
    return np.kron(grid, np.ones((factor, factor), dtype=grid.dtype))


def crop_bbox(grid: np.ndarray, bg: int = 0) -> np.ndarray:
    """Crop the grid to the bounding box of non-``bg`` cells."""
    mask = grid != bg
    if not mask.any():
        return grid
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return grid[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def pad_to(grid: np.ndarray, h: int, w: int, fill: int = 0) -> np.ndarray:
    if grid.shape[0] > h or grid.shape[1] > w:
        raise ValueError("target size smaller than grid")
    out = np.full((h, w), fill, dtype=grid.dtype)
    out[:grid.shape[0], :grid.shape[1]] = grid
    return out
