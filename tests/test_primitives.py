import numpy as np
import pytest

from arc.dsl.primitives import (
    crop_bbox,
    pad_to,
    palette_swap,
    reflect,
    rotate,
    scale,
    translate,
)


def test_rotate_90_then_270_returns_original():
    g = np.array([[1, 2], [3, 4]])
    out = rotate(rotate(g, 1), 3)
    assert np.array_equal(out, g)


def test_reflect_axis_0_flips_rows():
    g = np.array([[1, 2], [3, 4]])
    out = reflect(g, axis=0)
    assert np.array_equal(out, np.array([[3, 4], [1, 2]]))


def test_palette_swap_maps_values():
    g = np.array([[0, 1], [1, 2]])
    out = palette_swap(g, {1: 5})
    assert np.array_equal(out, np.array([[0, 5], [5, 2]]))


def test_translate_shifts_and_fills():
    g = np.array([[1, 2], [3, 4]])
    out = translate(g, dy=1, dx=0, fill=0)
    assert np.array_equal(out, np.array([[0, 0], [1, 2]]))


def test_scale_factor_two_doubles_each_cell():
    g = np.array([[1, 2]])
    out = scale(g, factor=2)
    assert np.array_equal(out, np.array([[1, 1, 2, 2], [1, 1, 2, 2]]))


def test_crop_bbox_strips_padding():
    g = np.array([[0, 0, 0], [0, 1, 2], [0, 0, 0]])
    out = crop_bbox(g, bg=0)
    assert np.array_equal(out, np.array([[1, 2]]))


def test_pad_to_raises_when_too_small():
    g = np.zeros((3, 3))
    with pytest.raises(ValueError):
        pad_to(g, 2, 2)
