"""Derive every score from the archived matrix of test predictions."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "results"


def summarize():
    info = json.loads((ROOT / "split.json").read_text())
    y = np.array(info["labels"])
    wrong = np.arange(10) != y[:, None]
    rows = {}
    for line in (ROOT / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        seed = r["seed"]
        key = (r["policy"], r["budget"], r["scale"])
        p = np.array(r["predictions"])
        assert p.shape == (497, 10) and r["parameters"] == 12346
        correct = p == y[:, None]
        per_image = correct[wrong].reshape(len(y), 9).mean(1)
        hit = (p == np.arange(10))[wrong].mean()
        covered = (y - seed) % 10 < r["budget"] // 10
        if r["policy"] == "middle":
            covered = (y - seed) % 10 < 5
        if r["policy"] == "swap2":
            covered = (y - seed) % 5 == 0
        metrics = [correct[~wrong].mean(), per_image.mean(), correct.all(1).mean(),
                   hit, per_image[covered].mean() if covered.any() else 0,
                   per_image[~covered].mean(), r["validation"][-1][1]]
        assert len(rows.setdefault(key, [])) == seed
        rows[key].append(metrics)
    assert len(rows) == 19 and all(len(v) == 10 for v in rows.values())
    return {k: 100 * np.array(v) for k, v in rows.items()}


if __name__ == "__main__":
    results = summarize()
    print("policy, budget, scale | aligned, conflict, robust, follow, in, out, val | conflict SD")
    for key, scores in results.items():
        print(key, scores.mean(0).round(2), round(scores[:, 1].std(ddof=1), 2))
    for scale in (2, 4):
        for budget in (10, 20, 40):
            gap = (results["spread", budget, scale] - results["focused", budget, scale])[:, 1]
            print(scale, budget, "paired gap", gap.mean().round(2), gap.std(ddof=1).round(2),
                  "range", gap.min().round(2), gap.max().round(2))
    archive = [json.loads(line) for line in (ROOT / "runs.jsonl").read_text().splitlines()]
    labels = np.array(json.loads((ROOT / "split.json").read_text())["labels"])
    for name in ("spread", "swap10", "balanced"):
        predictions = np.array([r["predictions"] for r in archive
                                if (r["policy"], r["budget"], r["scale"]) == (name, 20, 4)])
        by_offset = [100 * (predictions[:, np.arange(len(labels)), (labels + d) % 10]
                            == labels).mean() for d in range(1, 10)]
        print(name, "offsets 1 to 9", np.round(by_offset, 2),
              "excluding +5", np.delete(by_offset, 4).mean().round(2))
        if name == "spread":
            print("Seed 0, test index 4:", labels[4], predictions[0, 4])
