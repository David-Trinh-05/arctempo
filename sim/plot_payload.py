"""Render the held-out decision counts and paired cycle-time tradeoff."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_payload import METHODS, paired_cases
from panda import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "build/payload/results.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/media/payload-benchmark.png")
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    evaluation = data["evaluation"]
    figure, (decision, timing) = plt.subplots(1, 2, figsize=(10.8, 3.6), layout="constrained")
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    groups = [
        ("Executed, no saturation", "#248b79"),
        ("Executed, saturated", "#c47b4c"),
        ("Refused", "#8b99ae"),
    ]
    counts = np.array([
        [row["executed"] - row["saturation_runs"], row["saturation_runs"], row["refused"]]
        for row in (evaluation[m] for m in METHODS)
    ])
    left = np.zeros(len(METHODS))
    for (label, color), values in zip(groups, counts.T):
        bars = decision.barh(np.arange(len(METHODS)), values, left=left, label=label, color=color, height=.54)
        decision.bar_label(bars, [str(count) if count else "" for count in values],
                           label_type="center", color="white", fontsize=10, fontweight="bold")
        left += values
    decision.set_yticks(range(len(METHODS)), ["Point estimate", "Payload interval", "Exact load"])
    decision.invert_yaxis()
    decision.set(title="Decisions on evaluation paths", xlabel="Execution scenarios")
    decision.set_xlim(0, max(left) * 1.03)
    decision.legend(loc="upper center", bbox_to_anchor=(.5, -.22), frameon=False, ncol=2, fontsize=8)

    pairs = paired_cases(t for t in data["trials"] if t["split"] == "evaluation")
    deltas = sorted(
        100 * (pair["interval"]["duration_s"] / pair["estimate"]["duration_s"] - 1)
        for pair in pairs if all(row["status"] == "executed" for row in pair.values())
    )
    timing.axhline(0, color="#aeb9c4", linewidth=1)
    timing.bar(np.arange(1, len(deltas) + 1), deltas, color="#248b79", width=.75)
    timing.set(title="Cycle-time cost of the payload interval",
               xlabel="Paired cases, sorted by change", ylabel="Change vs. point estimate (%)")
    for axis in (decision, timing):
        axis.spines[["top", "right"]].set_visible(False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=150, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
