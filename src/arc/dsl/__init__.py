"""DSL primitives + registry."""

from arc.dsl.primitives import (
    crop_bbox,
    palette_swap,
    pad_to,
    reflect,
    rotate,
    scale,
    translate,
)
from arc.dsl.registry import PRIMITIVES, apply

__all__ = [
    "PRIMITIVES", "apply",
    "crop_bbox", "palette_swap", "pad_to", "reflect", "rotate",
    "scale", "translate",
]
