import json
from pathlib import Path

import numpy as np

from arc.io import load_task, task_train_pairs


def test_load_task_round_trip(tmp_path: Path):
    raw = {
        "train": [{"input": [[0, 1]], "output": [[1, 0]]}],
        "test": [{"input": [[0, 0]]}],
    }
    path = tmp_path / "t.json"
    path.write_text(json.dumps(raw))
    task = load_task(path)
    assert isinstance(task["train"][0]["input"], np.ndarray)
    pairs = task_train_pairs(task)
    assert len(pairs) == 1
    assert pairs[0][0].shape == (1, 2)
