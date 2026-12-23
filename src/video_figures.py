"""Figures for the 10-minute video: large fonts, one message each, redrawn from existing results only.

Reads results/ (validation queries, test 2 distractors, final test); recomputes nothing and writes only
into figures/video/. Model names follow the report: run 3 (run3, NT-Xent) and run 4 (run3_triplet).

    python src/video_figures.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from plots import GRID, plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures" / "video"

# name in the files -> (label, colour, line style, emphasised)
STYLE = {
    "cnn_run3": ("CNN run 3 (main)", "#2a78d6", "-", True),
    "cnn_run3_triplet": ("CNN run 4 (triplet)", "#7d52c7", "-", False),
    "cnn_run1": ("CNN run 1", "#16827c", "-", True),
    "cnn_run2": ("CNN run 2", "#eb6834", "-", False),
    "shazam": ("Shazam, tuned", "#33322e", "-", True),
    "shazam_untuned": ("Shazam, untuned", "#a9a8a2", ":", True),
}
RC = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 14,
      "ytick.labelsize": 14, "legend.fontsize": 14}
SIZE = (11, 4.6)  # fills the picture area of a 16:9 slide


def _finish(ax):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _label_ends(ax, ends, x_end, min_gap=2.6):
    """Name each line at its right end, nudging labels apart so they never overlap."""
    ends = sorted(ends, key=lambda e: e[0])
    placed = []
    for y, text, color in ends:
        if placed and y - placed[-1][0] < min_gap:
            y = placed[-1][0] + min_gap
        placed.append((y, text, color))
    for y, text, color in placed:
        ax.text(x_end + 0.12, y, text, color=color, va="center", fontsize=14, fontweight="bold")


def _plot(ax, x, y, name, faint=False):
    label, color, line, strong = STYLE[name]
    width = 1.4 if faint else (3.2 if strong else 2.0)
    ax.plot(x, y, line, color=color, marker="o", markersize=5 if faint else 7, linewidth=width,
            alpha=0.35 if faint else 1.0, label=label)


def validation_recall(systems, name, hard=True, faint=(), size=SIZE, title=None):
    """Validation recall@1 by noise level (2,000 queries, plus the 1,000 harder ones at -5/-10 dB when
    hard=True), one line per system, named at its right end; systems in `faint` drawn light."""
    levels = [np.nan, 10.0, 5.0, 0.0] + ([-5.0, -10.0] if hard else [])
    names = ["clean", "10", "5", "0", "−5", "−10"][:len(levels)]
    x = np.arange(len(levels))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        ends = []
        for system in systems:
            files = [RESULTS / f"{system}_val_queries.csv"] + ([RESULTS / f"{system}_val_hard_queries.csv"] if hard else [])
            q = pd.concat([pd.read_csv(f) for f in files])
            q["level"] = q["snr_db"].fillna(999.0)
            r = q.groupby("level")["hit"].mean()
            y = 100 * np.array([r[999.0] if np.isnan(v) else r[v] for v in levels])
            _plot(ax, x, y, system, faint=system in faint)
            color = STYLE[system][1]
            ends.append((y[-1], STYLE[system][0], "#b5b4ae" if system in faint else color))
            print(f"  {name}: {system}", " ".join(f"{v:.1f}" for v in y))
        _label_ends(ax, ends, x[-1], min_gap=(2.8 if hard else 1.6))
        ax.set_xticks(x, names)
        ax.set_xlim(-0.2, len(levels) - 1 + (3.0 if size[0] < 9 else 1.9))
        ax.set_ylim(40, 101.5)
        ax.set_xlabel("Signal-to-noise ratio (dB): noise gets louder to the right")
        ax.set_ylabel("Right song first (%)")
        if title:
            ax.set_title(title, loc="left", fontweight="bold")
        _finish(ax)
        _save(fig, name)


def database_size(systems=("shazam_untuned", "cnn_run3_triplet", "cnn_run3", "shazam"), name="database_size.png"):
    """Test 2: recall@1 at -5/-10 dB as songs are added to the validation index."""
    distractors = pd.concat([pd.read_csv(RESULTS / "distractors" / "queries.csv"),
                             pd.read_csv(RESULTS / "distractors" / "run3" / "queries.csv"),
                             pd.read_csv(RESULTS / "distractors" / "run3_triplet" / "queries.csv")])
    hard = distractors[distractors["snr_db"] <= -5]
    sizes = [0, 500, 2000]
    x = np.arange(len(sizes))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
        ends = []
        for system in systems:
            r = hard[hard["system"] == system].groupby("distractors")["hit"].mean().reindex(sizes)
            y = 100 * r.values
            _plot(ax, x, y, system)
            ends.append((y[-1], STYLE[system][0], STYLE[system][1]))
        _label_ends(ax, ends, x[-1])
        ax.set_xticks(x, [f"{100 + k:,} songs" for k in sizes])
        ax.set_xlim(-0.2, len(sizes) - 1 + 0.75)
        ax.set_xlabel("Songs in the database (100 validation songs + unrelated FMA songs)")
        ax.set_ylabel("Right song first,\n−5 and −10 dB (%)")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}"))
        _finish(ax)
        _save(fig, name)


def final_test():
    """Final test: recall@1 and position accuracy by level; run 3 and both Shazams, other CNNs faint."""
    table = pd.read_csv(RESULTS / "final_test" / "all_systems_by_level.csv")
    levels = ["clean", "10 dB", "5 dB", "0 dB", "-5 dB", "-10 dB"]
    names = ["clean", "10", "5", "0", "−5", "−10"]
    x = np.arange(len(levels))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=SIZE, layout="constrained")
        panels = [("recall_at_1", "recall_low", "recall_high", "Right song first (%)"),
                  ("position_accuracy", "position_low", "position_high", "Right song and moment (%)")]
        for ax, (column, low, high, title) in zip(axes, panels):
            for name in ["cnn_run1", "cnn_run2", "cnn_run3_triplet"]:
                s = table[table["system"] == name].set_index("snr").loc[levels]
                label, color, line, _ = STYLE[name]
                ax.plot(x, 100 * s[column], "-", color="#b9c6d8", linewidth=1.2, zorder=1)
            for name in ["shazam_untuned", "cnn_run3", "shazam"]:
                s = table[table["system"] == name].set_index("snr").loc[levels]
                color = STYLE[name][1]
                ax.fill_between(x, 100 * s[low], 100 * s[high], color=color, alpha=0.12, linewidth=0)
                _plot(ax, x, 100 * s[column].values, name)
            ax.set_xticks(x, names)
            ax.set_xlabel("Signal-to-noise ratio (dB)")
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_ylim(38, 101)
            _finish(ax)
        handles, labels = axes[0].get_legend_handles_labels()
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], color="#b9c6d8", linewidth=1.2))
        labels.append("CNN runs 1, 2, 4")
        axes[0].legend(handles, labels, loc="lower left", frameon=False)
        _save(fig, "final_test.png")


def cost():
    """Final test: index memory per hour of audio and median time per query."""
    names = ["cnn_run3", "shazam", "shazam_untuned"]
    memory, latency = [], []
    table = pd.read_csv(RESULTS / "final_test" / "all_systems_by_level.csv")
    for name in names:
        system = pd.read_csv(RESULTS / "final_test" / f"{name}_system.csv", index_col=0)["value"]
        memory.append(float(system["memory_bytes"]) / 1e6 / (float(system["audio_s"]) / 3600))
        q = pd.read_csv(RESULTS / "final_test" / f"{name}_queries.csv")
        latency.append(1000 * q["time_total_s"].median())
    labels = [STYLE[n][0] for n in names]
    colors = [STYLE[n][1] for n in names]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=SIZE, layout="constrained")
        for ax, values, title, unit in [(axes[0], memory, "Index memory per hour of audio", "MB/h"),
                                        (axes[1], latency, "Time per query (one CPU thread)", "ms")]:
            y = np.arange(len(names))[::-1]
            ax.barh(y, values, color=colors, height=0.6)
            for yi, v in zip(y, values):
                ax.text(v + max(values) * 0.02, yi, f"{v:.1f} {unit}", va="center", fontsize=15)
            ax.set_yticks(y, labels)
            ax.set_xlim(0, max(values) * 1.3)
            ax.set_title(title, loc="left", fontweight="bold")
            ax.xaxis.set_visible(False)
            for side in ("top", "right", "bottom"):
                ax.spines[side].set_visible(False)
        axes[1].set_yticks([])
        axes[1].spines["left"].set_visible(False)
        _save(fig, "cost.png")
    print("  memory MB/h:", [round(m, 2) for m in memory], " latency ms:", [round(t, 1) for t in latency])


def embedding_scores():
    """Run 3 on validation: median cosine of a query to its right song and to the best wrong song
    (100 and 2,100 songs indexed), by noise level. Reads results/embeddings/run3_queries.csv."""
    q = pd.read_csv(RESULTS / "embeddings" / "run3_queries.csv")
    q["level"] = q["snr_db"].fillna(999.0)
    levels = [999.0, 10.0, 5.0, 0.0, -5.0, -10.0]
    x = np.arange(len(levels))
    med = q.groupby("level")[["true_score", "best_wrong_100", "best_wrong_2100"]].median().reindex(levels)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
        lines = [("true_score", "query → its own song", "#2a78d6", "-", 3.2),
                 ("best_wrong_100", "query → best wrong song, 100 songs", "#a9a8a2", "--", 2.4),
                 ("best_wrong_2100", "query → best wrong song, 2,100 songs", "#33322e", "--", 2.4)]
        ends = []
        for column, label, color, line, width in lines:
            ax.plot(x, med[column].values, line, color=color, marker="o", markersize=7, linewidth=width)
            ends.append((med[column].values[-1], label, color))
        _label_ends(ax, ends, x[-1], min_gap=0.04)
        ax.set_xticks(x, ["clean", "10", "5", "0", "−5", "−10"])
        ax.set_xlim(-0.2, len(levels) + 2.2)
        ax.set_ylim(0.4, 1.0)
        ax.set_xlabel("Signal-to-noise ratio (dB)")
        ax.set_ylabel("Similarity (cosine, median)")
        _finish(ax)
        _save(fig, "embedding_scores.png")
    print("  medians:\n", med.round(3).to_string())


def wrong_moments():
    """Right song, wrong moment (> 1 s off), validation: how alike the true and the chosen moment are
    (cosine of the clean log-mel spectrograms, mean removed), one dot per error, against two random
    moments of a song. Reads results/position_errors.csv and results/position_reference_similarity.csv."""
    errors = pd.read_csv(RESULTS / "position_errors.csv")
    errors = errors[errors["error_s"].abs() > 1].dropna(subset=["similarity"])
    reference = pd.read_csv(RESULTS / "position_reference_similarity.csv")["similarity"]
    groups = [("Two random moments\nof one song", reference, "#a9a8a2"),
              ("CNN run 1", errors.loc[errors["system"] == "cnn_run1", "similarity"], "#2a78d6"),
              ("CNN run 2", errors.loc[errors["system"] == "cnn_run2", "similarity"], "#eb6834"),
              ("Shazam, tuned", errors.loc[errors["system"] == "shazam", "similarity"], "#33322e")]
    rng = np.random.default_rng(0)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
        y = np.arange(len(groups))[::-1]
        for yi, (label, values, color) in zip(y, groups):
            ax.scatter(values, yi + rng.uniform(-0.22, 0.22, len(values)), s=14, color=color, alpha=0.35,
                       linewidths=0)
            m = np.median(values)
            ax.scatter([m], [yi], s=260, color=color, edgecolors="white", linewidths=2, zorder=3)
            ax.text(1.04, yi, f"typical: {m:.2f}", va="center", fontsize=15, color=color, fontweight="bold")
        ax.axvline(0.8, color="#8a8984", linestyle=":", linewidth=1.5)
        ax.text(0.8, len(groups) - 0.4, "near-identical", ha="center", fontsize=13, color="#6b6880")
        ax.set_yticks(y, [g[0] for g in groups])
        ax.set_xlim(-0.2, 1.3)
        ax.set_ylim(-0.6, len(groups) - 0.2)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0\nunrelated", "0.2", "0.4", "0.6", "0.8", "1\nidentical"])
        ax.set_xlabel("How alike two moments of the same song are (each dot = one pair of moments)")
        _finish(ax)
        ax.grid(axis="y", visible=False)
        _save(fig, "wrong_moments.png")


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


if __name__ == "__main__":
    validation_recall(["shazam_untuned", "cnn_run1"], "step1_run1_untuned.png", hard=False)
    validation_recall(["shazam_untuned", "cnn_run1", "cnn_run2", "shazam"], "step2_four_systems.png", size=(7.2, 4.6))
    validation_recall(["shazam_untuned", "cnn_run1", "cnn_run2", "cnn_run3_triplet", "cnn_run3", "shazam"],
                      "step3_all_systems.png", faint=("shazam_untuned", "cnn_run1", "cnn_run2"))
    database_size()
    database_size(("shazam_untuned", "cnn_run2", "cnn_run1", "shazam"), "database_size_runs12.png")
    final_test()
    cost()
    embedding_scores()
    wrong_moments()
