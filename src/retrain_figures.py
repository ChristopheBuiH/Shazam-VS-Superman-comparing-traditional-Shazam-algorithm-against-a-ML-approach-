"""Figures for the retrained models A (run3, NT-Xent) and C (run3_triplet, triplet loss), read from existing
results only (nothing is recomputed).

  figures/retraining/retrain_validation.png      a. selection score per epoch; b. validation recall@1 by noise level
  figures/retraining/retrain_database_size.png   test 2 (database size) for both Shazams, run 2, A and C
  figures/retraining/all_runs_loss_lr.png        loss and learning rate per epoch for runs 1, 2, A and C

Run from the repo root: python src/retrain_figures.py
"""
from pathlib import Path

import math

import pandas as pd

from plots import BLUE, GRID, ORANGE, TEXT_SECONDARY, plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures" / "retraining"
PURPLE = "#7d52c7"
SHAZAM = "#4d4c48"
SIZES = [0, 500, 2000]
LEVELS = [10, 5, 0, -5, -10]

SYSTEMS = [  # name in the result files, label, colour, line style
    ("shazam_untuned", "Shazam (untuned)", "#b5b4ae", ":"),
    ("shazam", "Shazam (tuned)", SHAZAM, "-"),
    ("cnn_run1", "CNN run 1", "#8a8984", "--"),
    ("cnn_run2", "CNN run 2", ORANGE, "-"),
    ("cnn_run3", "A: NT-Xent, 640 crops", BLUE, "-"),
    ("cnn_run3_triplet", "C: triplet, 640 crops", PURPLE, "-"),
]


def style(ax, title):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left")


def end_labels(ax, x, ends, gap, **kw):
    """Write each line's last value at x, pushed apart by at least `gap` (data units) so none overlap."""
    placed = []
    for y, color in sorted(ends):
        y_text = max(y, placed[-1] + gap) if placed else y
        placed.append(y_text)
        ax.text(x, y_text, f"{y:.0f}", va="center", fontsize=8.5, color=color, **kw)


def validation():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")

    ax = axes[0]
    for run, text, color in [("run3", "A: NT-Xent", BLUE), ("run3_triplet", "C: triplet (margin 0.4)", PURPLE)]:
        e = pd.read_csv(RESULTS / "cnn_runs" / run / "epochs.csv")
        score = e["selection_score"]
        ax.plot(e["epoch"], 100 * score, color=color, linewidth=1.8, label=text)
        best = score.idxmax()
        ax.plot(e["epoch"][best], 100 * score[best], "o", color=color)
        ax.annotate(f"kept: epoch {e['epoch'][best]}, {100 * score[best]:.1f}%", (e["epoch"][best], 100 * score[best]),
                    xytext=(0, 9 if run == "run3_triplet" else -16), textcoords="offset points", ha="center",
                    fontsize=8.5, color=color)
    ax.set_xlabel("Epoch (65 steps of 640 crops each)")
    ax.set_ylabel("Mean recall@1 at 10 to −10 dB (%)")
    ax.set_ylim(35, 90)
    ax.set_xlim(0, 101)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    style(ax, "a. Selection score during training")

    ax = axes[1]
    ends = []
    for name, text, color, line in SYSTEMS:
        q = pd.concat([pd.read_csv(RESULTS / f"{name}_val_queries.csv"),
                       pd.read_csv(RESULTS / f"{name}_val_hard_queries.csv")])
        r = q.dropna(subset=["snr_db"]).groupby("snr_db")["hit"].mean().reindex(LEVELS)
        ax.plot(LEVELS, 100 * r.values, line, color=color, marker="o", linewidth=2, label=text)
        ends.append((100 * r.values[-1], color))
    end_labels(ax, -10.5, ends, gap=1.6, ha="left")
    ax.set_xticks(LEVELS, [f"{s:g}" if s >= 0 else f"−{-s:g}" for s in LEVELS])
    ax.set_xlim(11, -12)
    ax.set_xlabel("Signal-to-noise ratio (dB)")
    ax.set_ylabel("Recall@1 (%)")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    style(ax, "b. Validation recall@1, 100 songs (500 queries per level)")
    save(fig, "retrain_validation.png")


def database_size():
    q = pd.concat([pd.read_csv(RESULTS / "distractors" / "queries.csv"),
                   pd.read_csv(RESULTS / "distractors" / "run3" / "queries.csv"),
                   pd.read_csv(RESULTS / "distractors" / "run3_triplet" / "queries.csv")])
    systems = [s for s in SYSTEMS if s[0] != "cnn_run1"]
    songs = {k: 100 + k for k in SIZES}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, (label, mask) in zip(axes[:2], [("a. Noise at 10, 5 and 0 dB", q["snr_db"] >= 0),
                                            ("b. Noise at −5 and −10 dB", q["snr_db"] < 0)]):
        ends = []
        for name, text, color, line in systems:
            r = q[mask & (q["system"] == name)].groupby("distractors")["hit"].mean()
            ax.plot([songs[k] for k in r.index], 100 * r.values, line, color=color, marker="o", linewidth=2, label=text)
            ends.append((100 * r.values[-1], color))
        end_labels(ax, songs[SIZES[-1]] * 1.08, ends, gap=(ax.get_ylim()[1] - ax.get_ylim()[0]) / 28)
        ax.set_xscale("log")
        ax.set_xticks([songs[k] for k in SIZES], [f"{songs[k]:,}" for k in SIZES])
        ax.minorticks_off()
        ax.set_xlim(85, 3000)
        ax.set_xlabel("Songs in the index (100 validation + distractors)")
        style(ax, label)
    axes[0].set_ylabel("Recall@1 (%)")
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.36), fontsize=8.5)  # above untuned Shazam

    ax = axes[2]
    hard = q[q["snr_db"] == -10]
    for name, text, color, _ in systems:
        if name == "shazam_untuned":  # right song: median 2 hashes, best wrong 3-4, so 150-200%: off the scale
            continue
        g = hard[hard["system"] == name].groupby("distractors")
        true, wrong = g["true_score"].median(), g["best_wrong_score"].median()
        ratio = wrong / true
        ax.plot([songs[k] for k in ratio.index], 100 * ratio.values, color=color, marker="o", linewidth=2, label=text)
    ax.axhline(100, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    ax.text(90, 111, "dotted line: equal scores\nabove it, a wrong song wins", fontsize=8, color=TEXT_SECONDARY, va="top")
    ax.set_xscale("log")
    ax.set_xticks([songs[k] for k in SIZES], [f"{songs[k]:,}" for k in SIZES])
    ax.minorticks_off()
    ax.set_xlim(85, 3000)
    ax.set_ylim(60, 112)
    ax.set_xlabel("Songs in the index")
    ax.set_ylabel("Best wrong song's score, % of right song's")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5,
              title="Medians. Shazam: hashes; CNNs: cosine\nUntuned Shazam off scale (150–200%)", title_fontsize=8)
    style(ax, "c. At −10 dB: how close the best wrong song gets")
    save(fig, "retrain_database_size.png")


def training_curves():
    """Training loss (as a share of its untrained value), validation loss and learning rate, all four runs.

    The training losses differ in kind and in chance level: NT-Xent over 128 crops (runs 1 and 2,
    ln 127), over 640 crops (A, ln 639), and the triplet loss (C, about its 0.4 margin). Dividing
    each by its untrained value makes them start at 1. The validation loss is the same yardstick for
    every run: NT-Xent on the same 3,200 validation pairs, batched by 64 pairs."""
    runs = [("run1", "CNN run 1: Adam, 128 crops", "#8a8984", "--", math.log(127)),
            ("run2", "CNN run 2: Adam, 128 crops, harder noise", ORANGE, "-", math.log(127)),
            ("run3", "A: LAMB, 640 crops, NT-Xent", BLUE, "-", math.log(639)),
            ("run3_triplet", "C: LAMB, 640 crops, triplet", PURPLE, "-", 0.4)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    for run, text, color, line, chance in runs:
        e = pd.read_csv(RESULTS / "cnn_runs" / run / "epochs.csv")
        kept = int(pd.read_csv(RESULTS / f"cnn_{run}_val_system.csv", index_col=0).loc["epoch", "value"])
        axes[0].plot(e["epoch"], e["train_loss"] / chance, line, color=color, linewidth=2, label=text)
        axes[1].plot(e["epoch"], e["val_loss"], line, color=color, linewidth=2, label=text)
        at = e[e["epoch"] == kept]
        axes[1].plot(at["epoch"], at["val_loss"], "o", color=color, markersize=7)
        st = pd.read_csv(RESULTS / "cnn_runs" / run / "steps.csv", usecols=["epoch", "step", "lr"])
        per_epoch = st.groupby("epoch")["step"].transform("count")
        position = st["epoch"] - 1 + (st.groupby("epoch").cumcount() + 1) / per_epoch
        axes[2].plot(position, st["lr"], line, color=color, linewidth=2, label=text)
    axes[0].set_ylabel("Training loss ÷ untrained value")
    axes[0].set_yscale("log")
    style(axes[0], "a. Training loss (each run's own loss)")
    axes[1].set_ylabel("Validation loss (NT-Xent, same pairs)")
    axes[1].set_yscale("log")
    axes[1].text(0.97, 0.97, "dots: kept epoch", transform=axes[1].transAxes, ha="right", va="top", fontsize=8.5,
                 color=TEXT_SECONDARY)
    style(axes[1], "b. Validation loss, same yardstick for all")
    axes[2].set_ylabel("Learning rate")
    axes[2].set_yscale("log")
    style(axes[2], "c. Learning rate (cosine decay to 1e-7)")
    axes[2].text(60, 4e-5, "A and C: same schedule\n(the lines overlap)", fontsize=8.5, color=TEXT_SECONDARY)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    for ax in axes:
        ax.set_xlabel("Epoch (21,000 training pairs)")
        ax.set_xlim(0, 101)
    save(fig, "all_runs_loss_lr.png")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(OUT / name)


if __name__ == "__main__":
    validation()
    database_size()
    training_curves()
