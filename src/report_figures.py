"""Figures sized for the final report (IEEE two-column), redrawn from existing results only.

Reads results/final_test/all_systems_by_level.csv; recomputes nothing and writes only into
figures/report/. The report names the retrained models by run number: run 3 (run3, NT-Xent)
and run 4 (run3_triplet, triplet loss), called A and C in the deck and the notes.

    python src/report_figures.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from plots import GRID, plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "report"
SYSTEMS = [  # name in the files, label, colour, line style
    ("cnn_run3", "CNN run 3 (main): NT-Xent, 640 crops", "#2a78d6", "-"),
    ("cnn_run3_triplet", "CNN run 4: triplet loss, 640 crops", "#7d52c7", "-"),
    ("cnn_run1", "CNN run 1: NT-Xent, 128 crops", "#8a8984", "--"),
    ("cnn_run2", "CNN run 2: run 1 + harder noise", "#eb6834", "-"),
    ("shazam", "Shazam, tuned", "#4d4c48", "-"),
    ("shazam_untuned", "Shazam, untuned", "#b5b4ae", ":"),
]
MAIN = ("cnn_run3", "shazam")
LEVELS = ["clean", "10 dB", "5 dB", "0 dB", "-5 dB", "-10 dB"]
LEVEL_NAMES = ["clean", "10", "5", "0", "−5", "−10"]


def test_recall_position():
    table = pd.read_csv(ROOT / "results" / "final_test" / "all_systems_by_level.csv")
    x = np.arange(len(LEVELS))
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}):
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.85), layout="constrained")
        panels = [("recall_at_1", "recall_low", "recall_high", "Recall@1 (%)", "a. Recall@1 (right song)"),
                  ("position_accuracy", "position_low", "position_high", "Position accuracy (%)",
                   "b. Position accuracy (right song, start within ±0.5 s)")]
        for ax, (column, low, high, ylabel, title) in zip(axes, panels):
            for name, label, color, line in SYSTEMS:
                s = table[table["system"] == name].set_index("snr").loc[LEVELS]
                ax.plot(x, 100 * s[column], line, color=color, marker="o", markersize=3.5,
                        linewidth=1.8 if name in MAIN else 1.2, label=label)
                ax.fill_between(x, 100 * s[low], 100 * s[high], color=color, alpha=0.10, linewidth=0)
            ax.set_xticks(x, LEVEL_NAMES)
            ax.set_xlabel("Signal-to-noise ratio (dB)")
            ax.set_ylabel(ylabel)
            ax.grid(color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.set_title(title, loc="left")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "test_recall_position.png", dpi=300)
        plt.close(fig)
    print("wrote", (OUT / "test_recall_position.png").relative_to(ROOT))


def retraining():
    """Runs 3 and 4 on validation: a. recall@1 by noise level (the 2,000 validation and 1,000 harder
    queries, 100-song index); b. test 2, recall@1 at -5/-10 dB against the number of songs indexed.
    Reads results/*_val[_hard]_queries.csv and results/distractors/ (main, run3, run3_triplet)."""
    levels = [10.0, 5.0, 0.0, -5.0, -10.0]
    order = ["shazam_untuned", "cnn_run1", "cnn_run2", "shazam", "cnn_run3_triplet", "cnn_run3"]
    systems = {name: (label, color, line) for name, label, color, line in SYSTEMS}
    results = ROOT / "results"
    distractors = pd.concat([pd.read_csv(results / "distractors" / "queries.csv"),
                             pd.read_csv(results / "distractors" / "run3" / "queries.csv"),
                             pd.read_csv(results / "distractors" / "run3_triplet" / "queries.csv")])
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}):
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.85), layout="constrained")
        ax = axes[0]
        for name in order:
            label, color, line = systems[name]
            q = pd.concat([pd.read_csv(results / f"{name}_val_queries.csv"),
                           pd.read_csv(results / f"{name}_val_hard_queries.csv")])
            r = q.dropna(subset=["snr_db"]).groupby("snr_db")["hit"].mean().reindex(levels)
            ax.plot(range(len(levels)), 100 * r.values, line, color=color, marker="o", markersize=3.5,
                    linewidth=1.8 if name in ("cnn_run3", "cnn_run3_triplet", "shazam") else 1.2, label=label)
        ax.set_xticks(range(len(levels)), ["10", "5", "0", "−5", "−10"])
        ax.set_xlabel("Signal-to-noise ratio (dB)")
        ax.set_ylabel("Recall@1 (%)")
        ax.set_title("a. Validation recall@1, 100 songs", loc="left")

        ax = axes[1]
        hard = distractors[distractors["snr_db"] <= -5]
        sizes = [0, 500, 2000]
        for name in order:
            if name == "cnn_run1":  # not in the figure of the deck either: run 2 is run 3's reference
                continue
            label, color, line = systems[name]
            r = hard[hard["system"] == name].groupby("distractors")["hit"].mean().reindex(sizes)
            ax.plot([100 + k for k in sizes], 100 * r.values, line, color=color, marker="o", markersize=3.5,
                    linewidth=1.8 if name in ("cnn_run3", "cnn_run3_triplet", "shazam") else 1.2)
        ax.set_xscale("log")
        ax.set_xticks([100 + k for k in sizes], [f"{100 + k:,}" for k in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Songs in the index (100 validation + distractors)")
        ax.set_ylabel("Recall@1 at −5 and −10 dB (%)")
        ax.set_title("b. Database size (test 2), heavy noise", loc="left")
        for ax in axes:
            ax.grid(color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
        handles, labels = axes[0].get_legend_handles_labels()
        keep = ["cnn_run3", "cnn_run3_triplet", "cnn_run1", "cnn_run2", "shazam", "shazam_untuned"]
        pairs = dict(zip(order, handles))
        fig.legend([pairs[n] for n in keep], [systems[n][0] for n in keep], loc="outside lower center", ncol=3,
                   frameon=False, fontsize=7.5)
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "retrain_recall.png", dpi=300)
        plt.close(fig)
    print("wrote", (OUT / "retrain_recall.png").relative_to(ROOT))


if __name__ == "__main__":
    test_recall_position()
    retraining()
