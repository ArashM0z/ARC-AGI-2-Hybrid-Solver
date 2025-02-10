"""Optional LLM proposer that suggests candidate DSL programs.

Used as a heuristic on top of brute-force search: the LLM is given the
train input/output pairs as ASCII grids and asked to propose a short
sequence of primitives + arguments. The proposed program is then validated
against all train pairs; only verified programs are returned.
"""
from __future__ import annotations

import json
import os
from typing import Sequence

import numpy as np

from arc.dsl.registry import PRIMITIVES
from arc.search import Program, Step

_SYSTEM = """You are an expert in the ARC (Abstraction and Reasoning Corpus) benchmark.
Given a list of (input, output) grid pairs, propose a short program from the
DSL below that maps every input to its output.

DSL primitives:
  rotate(k: int)              # k in {1,2,3}
  reflect(axis: int)          # axis in {0,1}
  translate(dy: int, dx: int) # in {-2,-1,0,1,2}
  scale(factor: int)          # in {2,3}
  palette_swap(mapping: dict[int,int])
  crop_bbox(bg: int = 0)

Reply ONLY with a JSON array of steps, each step being:
  {"name": "rotate", "kwargs": {"k": 1}}
""".strip()


def _grid_to_text(grid: np.ndarray) -> str:
    return "\n".join("".join(str(int(c)) for c in row) for row in grid)


def _user_prompt(train: Sequence[tuple[np.ndarray, np.ndarray]]) -> str:
    lines = ["Train pairs:"]
    for i, (inp, out) in enumerate(train):
        lines.append(f"--- pair {i} input ---")
        lines.append(_grid_to_text(inp))
        lines.append(f"--- pair {i} output ---")
        lines.append(_grid_to_text(out))
    lines.append("Return the JSON program.")
    return "\n".join(lines)


def _parse(payload: str) -> Program | None:
    payload = payload.strip()
    if payload.startswith("```"):
        payload = payload.split("```", 2)[1]
        payload = payload[payload.find("\n") + 1:]
    try:
        steps_raw = json.loads(payload)
    except json.JSONDecodeError:
        return None
    steps: list[Step] = []
    for s in steps_raw:
        name = s.get("name")
        if name not in PRIMITIVES:
            return None
        kwargs = s.get("kwargs", {})
        steps.append(Step(name=name,
                          kwargs=tuple((k, v) for k, v in kwargs.items())))
    return Program(steps=steps)


def propose_anthropic(train: Sequence[tuple[np.ndarray, np.ndarray]],
                      model: str = "claude-opus-4-7",
                      api_key: str | None = None) -> Program | None:
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("install `arc-prize[llm]` for the LLM proposer") from e

    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY must be set")
    client = anthropic.Anthropic(api_key=key)
    msg = client.messages.create(
        model=model,
        max_tokens=512,
        system=_SYSTEM,
        messages=[{"role": "user", "content": _user_prompt(train)}],
    )
    return _parse(msg.content[0].text)


def propose_openai(train: Sequence[tuple[np.ndarray, np.ndarray]],
                   model: str = "gpt-4o-mini",
                   api_key: str | None = None) -> Program | None:
    try:
        import openai
    except ImportError as e:
        raise RuntimeError("install `arc-prize[llm]` for the LLM proposer") from e
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY must be set")
    client = openai.OpenAI(api_key=key)
    msg = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": _user_prompt(train)},
        ],
        max_tokens=512,
    )
    return _parse(msg.choices[0].message.content)
