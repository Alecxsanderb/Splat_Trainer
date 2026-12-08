"""Training loss, seconds per iteration, and position learning rate over
training, one line per run. Saves a PNG for the paper.

AI-GENERATED (Claude, Anthropic). Visualization tooling only, kept in
splat/assisted/ per the project's AI-use policy. Imports nothing from the
human-written core; it only reads the CSVs the trainer writes.

Usage:
    python -m splat.assisted.plot_loss runs/a/log.csv runs/b/log.csv \
        --labels "Run A" "Run B" --logy --out figures/training.png

The first logged row(s) are left out of the s/it panel by default, since
they include warm-up (--skip).
"""


import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

COLUMNS = ("iteration", "loss", "s_per_it")


def read_log(path):
    """Read the needed columns of a log CSV into {column: float array}."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} has no data rows")
    missing = [c for c in COLUMNS if c not in rows[0]]
    if missing:
        raise SystemExit(f"{path} is missing columns: {', '.join(missing)}")

    def num(cell):
        cell = (cell or "").strip()
        return np.nan if cell.lower() in ("", "none", "nan") else float(cell)

    return {c: np.array([num(r[c]) for r in rows]) for c in COLUMNS}


def trailing_mean(y, window):
    """Trailing moving average; the first points average what's available."""
    out = np.empty_like(y)
    for i in range(len(y)):
        out[i] = np.nanmean(y[max(0, i + 1 - window): i + 1])
    return out


def main():
    p = argparse.ArgumentParser(description="Plot loss and s/it from log CSVs.")
    p.add_argument("csvs", nargs="+", type=Path)
    p.add_argument("--labels", nargs="+", help="one legend label per CSV")
    p.add_argument("--logy", action="store_true",
                   help="log-scale the loss axis")
    p.add_argument("--window", type=int, default=10,
                   help="moving-average window for s/it, in logged rows")
    p.add_argument("--skip", type=int, default=1,
                   help="logged rows to drop from the s/it panel (warm-up)")
    p.add_argument("--out", type=Path, default=Path("training.png"))
    args = p.parse_args()

    labels = args.labels or [path.parent.name or path.stem
                             for path in args.csvs]
    if len(labels) != len(args.csvs):
        p.error("--labels needs one label per CSV")

    runs = [read_log(path) for path in args.csvs]
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = [cycle[k % len(cycle)] for k in range(len(runs))]

    plt.rcParams.update({"font.size": 9})
    fig, (ax_loss, ax_time) = plt.subplots(1, 2, figsize=(8.0, 3.2))

    for run, label, color in zip(runs, labels, colors):
        x = run["iteration"]
        ax_loss.plot(x, run["loss"], color=color, linewidth=1.5, label=label)

        xs = x[args.skip:]
        spi = run["s_per_it"][args.skip:]
        ax_time.plot(xs, spi, color=color, linewidth=0.8, alpha=0.3)
        ax_time.plot(xs, trailing_mean(spi, args.window), color=color,
                     linewidth=1.8)

    ax_loss.set_title("Training loss")
    ax_loss.set_ylabel("loss (mean per logging interval)")
    if args.logy:
        ax_loss.set_yscale("log")
    ax_loss.legend()

    ax_time.set_title("Seconds per iteration")
    ax_time.set_ylabel("s / it")
    ax_time.legend(
        handles=[Line2D([], [], color="#555555", linewidth=0.8, alpha=0.4),
                 Line2D([], [], color="#555555", linewidth=1.8)],
        labels=["logged", f"moving avg ({args.window} pts)"])

    for ax in (ax_loss, ax_time):
        ax.set_xlabel("Iteration")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
