"""Read the mixed run's JSONL and publish the plot atomically without touching JAX."""

from pathlib import Path
import os
import argparse
import json
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

root = Path(os.environ["R1_RUNS"]) / "R4-B-Mix-42"
metrics = root / "metrics.jsonl"
image = root / "loss.png"


def draw():
    history = []
    for line in metrics.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            continue
        r = json.loads(line)
        while history and history[-1]["step"] >= r["step"]:
            history.pop()
        history.append(r)
    if not history:
        return
    steps = np.array([r["step"] for r in history])
    loss = np.array([r["loss"] for r in history])
    last = int(steps[-1])
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    fig.subplots_adjust(left=0.11, right=0.965, bottom=0.18, top=0.76)
    fig.text(
        0.055,
        0.895,
        "R4-B Mix    /    Training loss",
        fontsize=18,
        weight="bold",
        color="#183347",
    )
    fig.text(
        0.055,
        0.822,
        "10 prompts    ·    Batch 24    ·    20,000 optimization steps",
        fontsize=11,
        color="#556a79",
    )
    fig.text(
        0.962,
        0.895,
        f"{last:,} steps",
        ha="right",
        fontsize=16,
        weight="bold",
        color="#007c76",
    )
    fig.text(
        0.962,
        0.822,
        f"Latest loss   {loss[-1]:.5f}",
        ha="right",
        fontsize=11,
        color="#183347",
    )
    if last >= 1000:
        ax.set_yscale("log")
        ax.set_ylabel("Training loss (log scale)")
    else:
        ax.set_ylabel("Training loss")
        ax.set_ylim(bottom=0, top=1.16 * loss.max())
    ax.plot(
        steps,
        loss,
        color="#147f86",
        lw=1.8 if last < 500 else 1.1,
        marker="o" if last < 300 else None,
        ms=4,
        label="Logged interval mean",
    )
    if last >= 200:
        # Clip the first contributing interval to the trailing 200 steps.
        left = np.r_[0, steps[:-1]]
        smooth = []
        for i, b in enumerate(steps):
            w = np.maximum(0, np.minimum(b, steps) - np.maximum(left, b - 200))
            smooth.append(np.average(loss, weights=w))
        ax.plot(steps, smooth, color="#d76a24", lw=2, label="Trailing 200 steps")
    saved = [
        s
        for s in range(2000, last + 1, 2000)
        if (root / "checkpoints" / str(s) / "_CHECKPOINT_METADATA").exists()
    ]
    for i, s in enumerate(saved):
        ax.axvline(
            s,
            color="#64748b",
            ls=":",
            lw=1,
            label="Saved checkpoint" if not i else None,
        )
    ax.set_xlim(0, max(10, last * 1.02))
    ax.set_xlabel("Optimization step")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", alpha=0.21)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#aab9c2")
    ax.tick_params(colors="#43596a")
    ax.legend(loc="best", frameon=False, fontsize=9)
    tmp = image.with_suffix(".tmp.png")
    fig.savefig(tmp)
    plt.close(fig)
    tmp.replace(image)
    print(time.ctime(), last, loss[-1], saved, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    prev = None
    while True:
        if metrics.exists():
            state = (metrics.stat().st_size, (root / "checkpoints").stat().st_mtime_ns)
            if state != prev:
                draw()
                prev = state
        if not args.watch or (root / "checkpoints/20000/_CHECKPOINT_METADATA").exists():
            break
        time.sleep(15)
