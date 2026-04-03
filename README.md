# ARC-Prize Attempt

Hybrid symbolic search + (optional) LLM proposer for the
[ARC-AGI Prize](https://www.kaggle.com/competitions/arc-prize-2024) tasks.

## Approach

1. **DSL** of grid transforms — `rotate`, `reflect`, `palette_swap`,
   `translate`, `scale`, `crop_bbox`, `pad_to`. Each primitive returns a
   2-D NumPy array of the same dtype.
2. **Beam search** with iterative deepening (`max_depth × beam`) scored by
   fraction of cells that match each train output. Returns the shortest
   program that *exactly* reproduces every train pair.
3. **Optional LLM proposer** (`pip install -e ".[llm]"`) — Claude or GPT
   reads the train pairs as ASCII grids and emits a JSON program; the
   program is then *verified* against every train pair before being
   trusted. Used as a heuristic shortcut for tasks where pure search
   blows past the depth budget.

## Quickstart

```bash
pip install -e ".[dev]"
arc-solve path/to/task.json --max-depth 3 --beam 16
```

The CLI writes `prediction.json` with the recovered DSL program (or
`null`) and the test-pair predictions.

## Layout

```
src/arc/
├── dsl/
│   ├── primitives.py   # rotate, reflect, palette_swap, translate, scale, crop, pad
│   └── registry.py     # argument enumeration for the search loop
├── search.py           # iterative-deepening beam search
├── llm_proposer.py     # optional Anthropic / OpenAI proposers
├── io.py               # ARC task JSON loader
└── cli.py              # arc-solve entrypoint
tests/                  # primitives, search, JSON IO
```

## Why this design

Pure search over a tiny DSL recovers ~10–15% of training-set tasks at
`max_depth=3, beam=16` in seconds — high precision, low recall. The LLM
proposer is most useful as a *suggestion engine*: it bypasses the
combinatorial blowup at depth ≥ 4. Verifying the proposed program against
every train pair before submitting keeps precision near the symbolic
baseline.
