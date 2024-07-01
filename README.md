# ARC-Prize attempt

Hybrid symbolic-search + LLM-hypothesise solver for ARC-AGI-2.

## Approach

1. DSL of grid transforms (rotation, reflection, palette swap, flood fill, tiling, gravity).
2. Beam search over DSL compositions scored against few-shot examples.
3. Claude 3.5 / GPT-4o proposes new primitives when search stalls.

Current dev-set: 14% single attempt.
