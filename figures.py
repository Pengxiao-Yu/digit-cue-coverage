"""Generate figures for the report from the saved predictions, without fitting."""
import json
import matplotlib.pyplot as plt
import numpy as np
from analyze import ROOT, summarize

BLUE = "#184877"
GREEN = "#008579"
RED = "#bd512d"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbc7d0", "text.color": "#152f47",
                     "axes.labelcolor": "#152f47", "axes.titlelocation": "left"})

scores = summarize()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True, layout="constrained")
for scale, ax in zip((2, 4), axes):
    ax.set_title(f"Cue amplitude {scale}", weight="bold")
    ax.grid(axis="y", color="#e4ebed")
    ax.set_axisbelow(True)
    ax.axhline(scores["pixels", 0, 0][:, 1].mean(), color=BLUE, linestyle="--", lw=1.2)
    for policy, color, marker in [("focused", RED, "s"), ("spread", GREEN, "o")]:
        points = [scores["aligned", 0, scale][:, 1]]
        points.extend(scores[policy, n, scale][:, 1] for n in (10, 20, 40))
        ax.errorbar([0, 10, 20, 40], np.mean(points, axis=1),
                    yerr=np.std(points, axis=1, ddof=1), color=color,
                    marker=marker, capsize=4, lw=2, label=policy.capitalize())
    ax.set(ylim=(-4, 104), xticks=[0, 10, 20, 40], xlabel="Training cues replaced (%)")
axes[0].set_ylabel("Accuracy under conflict (%)")
axes[0].legend(loc="lower right", frameon=False)
fig.savefig(ROOT / "budget.png", dpi=220)
plt.close(fig)

runs = [json.loads(line) for line in (ROOT / "runs.jsonl").read_text().splitlines()]
info = json.loads((ROOT / "split.json").read_text())
y = np.array(info["labels"])
fig, axes = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
for policy, ax in zip(("focused", "spread"), axes):
    run = next(r for r in runs if r["seed"] == 0 and r["scale"] == 4
               and r["budget"] == 20 and r["policy"] == policy)
    p = np.array(run["predictions"])
    matrix = np.array([(p[y == i] == i).mean(0) for i in range(10)])
    im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1)
    ax.set(xticks=range(10), yticks=range(10), xlabel="Cue identity", ylabel="True digit")
    ax.set_title(policy.capitalize(), weight="bold")
fig.colorbar(im, ax=axes, label="Accuracy", shrink=.85)
fig.savefig(ROOT / "matrix.png", dpi=220)
