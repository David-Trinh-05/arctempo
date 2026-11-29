"""Plot paired transfer times and measured between-node violations."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from panda import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "build/benchmark/results.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/media/benchmark.png")
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#33475a",
        "axes.titlecolor": "#102236",
        "text.color": "#102236",
        "xtick.color": "#33475a",
        "ytick.color": "#33475a",
        "axes.edgecolor": "#a5b3bf",
    })
    fig, (timing, audit) = plt.subplots(1, 2, figsize=(11.4, 3.5), layout="constrained")
    masses = sorted({trial["mass_kg"] for trial in data["trials"]})
    for index, (key, label, color) in enumerate([
        ("quintic", "Fixed quintic", "#739ccd"),
        ("toppra", "TOPPRA", "#7c75b5"),
        ("arctempo", "ArcTempo", "#1a8c78"),
    ]):
        durations = [
            next(t["duration_s"] for t in data["trials"] if t["method"] == key and t["mass_kg"] == mass)
            for mass in masses
        ]
        bars = timing.bar(np.arange(len(masses)) + (index - 1) * .25, durations,
                          .23, color=color, label=label)
        timing.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    timing.set(title="Same path, three time laws", ylabel="Transfer time (s)", xlabel="Simulated payload")
    timing.set_xticks(range(len(masses)), [f"{mass:g} kg" for mass in masses])
    timing.set_ylim(0, 4.4)
    timing.legend(loc="upper left", frameon=False, ncol=3, fontsize=8)

    dense = data["resolution"]
    rounds = data["refinement"]["rounds"]
    audit.loglog([r["nodes"] for r in dense], [100 * (r["dense_ratio"] - 1) for r in dense],
                 "o-", color="#739ccd", label="Uniform grid")
    audit.loglog([r["nodes"] for r in rounds], [100 * (r["max_ratio"] - 1) for r in rounds],
                 "s-", color="#1a8c78", label="Targeted bisection")
    audit.axhline(.2, linestyle="--", linewidth=1, color="#97724b", label="0.2% audit threshold")
    audit.set(title="Limits between nodes at 7 kg", xlabel="Path grid nodes", ylabel="Peak sampled overshoot (%)")
    audit.set_xticks([9, 17, 33, 65, 129, 257], ["9", "17", "33", "65", "129", "257"])
    audit.legend(loc="upper right", frameon=False, fontsize=8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
