"""Training dashboard: redrawn by train.py after every epoch, from the run's CSV files.

    python src/plots_training.py results/cnn_runs/run1     (redraw by hand)

Eight panels, x axis in epochs:
  loss (training, smoothed, and validation), validation recall@1 and position
  accuracy per SNR level with Shazam's validation values as dashed lines,
  learning rate, similarity to the partner and to the closest wrong crop,
  how often the partner ranks first in its batch, gradient size, and how many
  of the 128 fingerprint dimensions are really used.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAIN, VAL = "#257de0", "#f47230"
SNR_COLORS = {"clean": "#257de0", "10dB": "#f47230", "5dB": "#00b894", "0dB": "#6a4ce2"}
SHAZAM_SNR = {"clean": "clean", "10 dB": "10dB", "5 dB": "5dB", "0 dB": "0dB"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.set_xlabel("epoch", fontsize=9, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8.5)


def _end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, lw=1))


def _per_snr(ax, epochs, prefix, shazam, column):
    for name, color in SNR_COLORS.items():
        ax.plot(epochs["epoch"], 100 * epochs[f"{prefix}_{name}"], color=color, lw=2, marker="o", ms=3)
        if shazam is not None and name in shazam.index:
            ax.axhline(100 * shazam.loc[name, column], color=color, lw=1.2, ls="--", alpha=0.8)
        _end_label(ax, epochs["epoch"].iloc[-1], 100 * epochs[f"{prefix}_{name}"].iloc[-1],
                   name.replace("dB", " dB"), color)
    best = epochs.loc[epochs["best"].astype(bool), "epoch"]
    if len(best):
        ax.axvline(best.iloc[-1], color=MUTED, lw=1, ls=":")
    ax.set_ylim(0, 100)


def dashboard(run_dir):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    steps = pd.read_csv(run_dir / "steps.csv")
    epochs = pd.read_csv(run_dir / "epochs.csv")
    per_epoch = config["steps_per_epoch"]
    steps["x"] = steps["step"] / per_epoch
    smooth = steps.rolling(max(per_epoch // 4, 1), min_periods=1)
    shazam_file = ROOT / "results" / "shazam_val_summary.csv"
    shazam = None
    if shazam_file.exists():
        shazam = pd.read_csv(shazam_file)
        shazam = shazam.assign(name=shazam["snr"].map(SHAZAM_SNR)).set_index("name")

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    (loss, recall, position, lr), (sims, top1, grad, spread) = axes

    loss.plot(steps["x"], steps["loss"], color=TRAIN, lw=0.6, alpha=0.25)
    loss.plot(steps["x"], smooth["loss"].mean(), color=TRAIN, lw=2, label="training (smoothed)")
    loss.plot(epochs["epoch"], epochs["val_loss"], color=VAL, lw=2, marker="o", ms=3, label="validation pairs")
    loss.legend(fontsize=8.5, frameon=False)
    _style(loss, "Loss (NT-Xent)")

    _per_snr(recall, epochs, "recall1", shazam, "recall_at_1")
    _style(recall, "Recall@1 (%) · CNN solid, Shazam dashed")
    _per_snr(position, epochs, "position", shazam, "position_accuracy")
    _style(position, "Position accuracy (%, ±0.5 s) · same lines")

    lr.plot(steps["x"], steps["lr"], color=TRAIN, lw=2)
    lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    _style(lr, "Learning rate")

    sims.plot(steps["x"], smooth["pos_sim"].mean(), color=TRAIN, lw=2, label="partner (training)")
    sims.plot(steps["x"], smooth["hardest_neg_sim"].mean(), color=VAL, lw=2, label="closest wrong crop (training)")
    sims.plot(epochs["epoch"], epochs["val_pos_sim"], color=TRAIN, lw=0, marker="o", ms=4, label="partner (validation)")
    sims.plot(epochs["epoch"], epochs["val_hardest_neg_sim"], color=VAL, lw=0, marker="o", ms=4,
              label="closest wrong (validation)")
    sims.legend(fontsize=8, frameon=False)
    _style(sims, "Cosine similarity: partner vs closest wrong crop")

    top1.plot(steps["x"], 100 * smooth["top1_in_batch"].mean(), color=TRAIN, lw=2, label="training (smoothed)")
    top1.plot(epochs["epoch"], 100 * epochs["val_top1_in_batch"], color=VAL, lw=2, marker="o", ms=3,
              label="validation pairs")
    top1.set_ylim(0, 100)
    top1.legend(fontsize=8.5, frameon=False)
    _style(top1, "Partner ranked first in its batch (%)")

    grad.plot(steps["x"], steps["grad_norm"], color=TRAIN, lw=0.6, alpha=0.25)
    grad.plot(steps["x"], smooth["grad_norm"].median(), color=TRAIN, lw=2)
    grad.set_yscale("log")
    _style(grad, "Gradient size (norm, log scale)")

    spread.plot(epochs["epoch"], epochs["effective_dims"], color=TRAIN, lw=2, marker="o", ms=3)
    spread.set_ylim(0, 128)
    last = epochs.iloc[-1]
    spread.text(0.02, 0.04, f"mean similarity between random indexed segments: {last['index_mean_sim']:.2f}\n"
                            "(near 1 = collapse: every fingerprint alike)", transform=spread.transAxes,
                fontsize=8.5, color=MUTED)
    _style(spread, "Fingerprint dimensions really used (of 128)")

    for ax in axes.flat:
        ax.set_xlim(0, max(config["epochs"], 1) + 0.5)
    done = int(last["epoch"])
    minutes = (epochs["train_s"] + epochs["val_s"]).mean() / 60
    best = epochs.loc[epochs["selection_score"].idxmax()]
    fig.suptitle(f"{config['name']}: epoch {done}/{config['epochs']}, {minutes:.1f} min per epoch, about "
                 f"{(config['epochs'] - done) * minutes / 60:.1f} h left · best epoch {int(best['epoch'])}: "
                 f"mean recall@1 at 10/5/0 dB {best['selection_score']:.1%} (dotted line)", x=0.01, ha="left", fontsize=12.5,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = run_dir / "dashboard.png"
    tmp = out.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=110)
    plt.close(fig)
    tmp.replace(out)
    return out


if __name__ == "__main__":
    print(dashboard(sys.argv[1]))
