import json
import sys
from pathlib import Path
from collections import defaultdict


def plot(source, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = defaultdict(list)
    with Path(source).open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("stage") == "train":
                    groups[row["device"]].append(row)
    if not groups:
        raise ValueError("No train events in metrics file")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    for axis, key in zip(axes, ("reward", "cost")):
        for device, rows in sorted(groups.items()):
            axis.plot([r[key] for r in rows], label=f"Device {device}", marker=".", linewidth=1.3)
        axis.set_ylabel(key.title())
        axis.grid(alpha=.2)
    axes[0].legend()
    axes[1].set_xlabel("Recorded decisions per device")
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("plots.py METRICS.jsonl OUTPUT.png")
    plot(*sys.argv[1:])
