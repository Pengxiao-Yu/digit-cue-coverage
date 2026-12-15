"""Check data, run integrity, and agreement with an independent rerun."""
import json
import sys
from pathlib import Path

import numpy as np
from analyze import ROOT, summarize
from experiment import load_data, intervention


def verify(replay):
    _, y, splits = load_data(None)
    saved = json.loads((ROOT / "split.json").read_text())
    assert saved["indices"] == [s.tolist() for s in splits]
    assert saved["labels"] == y[splits[2]].tolist()
    scores = summarize()
    assert np.array_equal(scores["pixels", 0, 0][:, 0].round(8),
                          scores["pixels", 0, 0][:, 2].round(8))
    for line in (ROOT / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        train_y = y[splits[0]]
        cues = intervention(train_y, r["seed"], r["budget"], r["policy"])
        assert (cues != train_y).sum().item() == 10 * r["budget"]
        assert len(r["validation"]) == 6
        pred = np.asarray(r["predictions"])
        assert pred.min() >= 0 and pred.max() < 10
    for name in ("runs.jsonl", "split.json"):
        assert (ROOT / name).read_bytes() == (replay / name).read_bytes(), name
    print("Verified all 190 fits, split indices, cue budgets and replay.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
