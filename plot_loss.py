"""Plot train/val loss from metrics.jsonl."""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot soul-mini training loss.")
    parser.add_argument("--metrics", default="metrics.jsonl")
    parser.add_argument("--out", default="loss.png")
    args = parser.parse_args()

    if not os.path.exists(args.metrics):
        print(f"error: {args.metrics} not found; train first", file=sys.stderr)
        return 1

    steps, train_losses, val_losses = [], [], []
    with open(args.metrics, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            steps.append(row["step"])
            train_losses.append(row["train_loss"])
            val_losses.append(row["val_loss"])

    if not steps:
        print(f"error: {args.metrics} has no metrics yet", file=sys.stderr)
        return 1

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, train_losses, label="train loss", color="#1f77b4")
    ax.plot(steps, val_losses, label="val loss", color="#d62728")
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("soul-mini training loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    plt.close(fig)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
