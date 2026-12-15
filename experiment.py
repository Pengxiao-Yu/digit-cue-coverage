"""Matched training runs and exhaustive interventions on a ten-way side channel."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

DIGEST = "68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2"
EPOCHS = 40


def load_data(path):
    if path:
        data = np.loadtxt(path, delimiter=",")
    else:
        from sklearn.datasets import load_digits
        pixels, labels = load_digits(return_X_y=True)
        data = np.column_stack((pixels, labels))
    assert hashlib.sha256(data.astype("u1").tobytes()).hexdigest() == DIGEST
    rng = np.random.default_rng(301)
    groups = [rng.permutation(np.flatnonzero(data[:, -1] == k)) for k in range(10)]
    splits = [np.concatenate([g[s] for g in groups])
              for s in (slice(100), slice(100, 130), slice(130, None))]
    assert len(np.unique(np.concatenate(splits))) == len(data)
    x = torch.tensor(data[:, :-1], dtype=torch.float32) / 16
    y = torch.tensor(data[:, -1], dtype=torch.long)
    return x, y, splits


def intervention(y, seed, budget, strategy):
    """Nested edits per class. Concentration rotates so each class has equal exposure."""
    rng = np.random.default_rng(200 + seed)
    chosen = []
    for digit in range(10):
        order = rng.permutation(np.flatnonzero(y.numpy() == digit))
        count = budget
        if strategy == "focused":
            count = 100 if (digit - seed) % 10 < budget // 10 else 0
        if strategy == "middle":
            count = 40 if (digit - seed) % 10 < 5 else 0
        if strategy == "swap2":
            count = 100 if (digit - seed) % 5 == 0 else 0
        chosen.extend(order[:count])
    cues = y.clone()
    # Give the spread and focused policies the same multiset of nonzero modular offsets.
    offsets = torch.tensor(rng.permutation(np.arange(len(chosen)) % 9 + 1))
    if strategy in ("swap2", "swap10"):
        offsets.fill_(5)
    if strategy == "balanced":
        # Shift each digit's j-th selected example by the same nonzero offset.
        # Each column permutes all ten labels and thus preserves cue counts.
        offsets = torch.arange(20).remainder(9).add(1).repeat(10)
    cues[chosen] = (y[chosen] + offsets) % 10
    assert (cues != y).sum().item() == budget * 10
    if strategy.startswith("swap") or strategy == "balanced":
        assert torch.equal(cues.bincount(), y.bincount())
    return cues


def features(x, cues, scale):
    return torch.cat((x, scale * torch.eye(10)[cues]), dim=1)


def train(x, y, splits, seed, strategy, budget, scale):
    tr, va, te = splits
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(74, 96), nn.ReLU(), nn.Linear(96, 48),
                          nn.ReLU(), nn.Linear(48, 10))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    order = torch.Generator().manual_seed(1000 + seed)
    cues = intervention(y[tr], seed, budget, strategy)
    inputs = features(x[tr], cues, scale)
    target = y[tr]
    history = []
    for epoch in range(1, EPOCHS + 1):
        for batch in torch.randperm(len(tr), generator=order).split(100):
            loss = nn.functional.cross_entropy(model(inputs[batch]), target[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch in (1, 5, 10, 20, 30, 40):
            with torch.no_grad():
                pred = model(features(x[va], (y[va] + 1) % 10, scale)).argmax(1)
                history.append([epoch, (pred == y[va]).float().mean().item()])
    with torch.no_grad():
        predictions = torch.stack([model(features(x[te], torch.full_like(y[te], c), scale))
                                   .argmax(1) for c in range(10)], dim=1)
    return dict(seed=seed, policy=strategy, budget=budget, scale=scale,
                parameters=sum(p.numel() for p in model.parameters()),
                validation=history, predictions=predictions.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="Optional local sklearn digits.csv.gz")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, splits = load_data(args.data)
    info = dict(indices=[s.tolist() for s in splits], labels=y[splits[2]].tolist(),
                torch=str(torch.__version__), numpy=np.__version__)
    (args.out / "split.json").write_text(json.dumps(info))
    designs = [("pixels", 0, 0)]
    for scale in (2, 4):
        designs.append(("aligned", 0, scale))
        for budget in (10, 20, 40):
            designs.extend((policy, budget, scale) for policy in ("spread", "focused"))
    designs.extend((policy, 20, 4) for policy in ("middle", "swap2", "swap10", "balanced"))
    with (args.out / "runs.jsonl").open("w") as output:
        for seed in range(10):
            for policy, budget, scale in designs:
                result = train(x, y, splits, seed, policy, budget, scale)
                output.write(json.dumps(result, separators=(",", ":")) + "\n")
            output.flush()
            print("Completed seed", seed, flush=True)


if __name__ == "__main__":
    main()
