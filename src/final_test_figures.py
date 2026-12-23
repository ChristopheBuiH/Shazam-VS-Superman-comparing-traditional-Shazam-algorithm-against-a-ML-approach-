"""More figures comparing all six systems on the final test (added 2026-12-11, after the run).

Reads results/final_test/ (and the validation results, for the comparison with validation);
recomputes nothing and changes no result. Complements the four figures of final_test.py report.

    python src/final_test_figures.py  ->  figures/final_test/
        recall5_and_gap_to_A.png   a. recall@5 by level; b. each system's recall@1 minus A's (paired, 95% interval)
        accuracy_vs_cost.png       recall@1 against index memory and against latency
        validation_vs_test.png     test minus validation, recall@1 and position accuracy, per level
        scorecard.png              every metric for every system, coloured by rank
"""
from pathlib import Path

import numpy as np
import pandas as pd

from final_test import LEVEL_NAMES, LEVELS, SYSTEMS, level_of
from plots import GRID, TEXT_SECONDARY, plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_test"
FIGURES = ROOT / "figures" / "final_test"
MAIN = "cnn_run3"
LABEL = {n: l for n, l, *_ in SYSTEMS}
SHORT = {"cnn_run3": "CNN A (main)", "cnn_run3_triplet": "CNN C", "cnn_run1": "CNN run 1", "cnn_run2": "CNN run 2",
         "shazam": "Shazam, tuned", "shazam_untuned": "Shazam, untuned"}
HEAVY, MILD = [-5.0, -10.0], [10.0, 5.0, 0.0]


def style(ax, title):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left")


def load():
    summary = pd.read_csv(OUT / "all_systems_by_level.csv")
    queries = {n: pd.read_csv(OUT / f"{n}_queries.csv").set_index("query_id").sort_index() for n, *_ in SYSTEMS}
    systems = {n: pd.read_csv(OUT / f"{n}_system.csv", index_col=0)["value"] for n, *_ in SYSTEMS}
    return summary, queries, systems


def rates(summary, name, column):
    return summary[summary["system"] == name].set_index("snr").loc[level_of(LEVELS), column].to_numpy()


def at_levels(q, levels):
    return q[q["snr_db"].isin(levels)]


def recall5_and_gap(summary, queries):
    x = np.arange(len(LEVELS))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for name, label, color, line, _ in SYSTEMS:
        axes[0].plot(x, 100 * rates(summary, name, "recall_at_5"), line, color=color, marker="o", linewidth=2, label=label)
    axes[0].set_ylabel("Recall@5 (%)")
    style(axes[0], "a. Recall@5: the right song among the top 5")
    # b. Paired difference to A, per level: (only other right - only A right) / n, with a paired 95% interval
    a = queries[MAIN]
    others = [s for s in SYSTEMS if s[0] != MAIN]
    width = 0.8 / len(others)
    for k, (name, label, color, *_) in enumerate(others):
        b = queries[name]
        diffs, half = [], []
        for level in LEVELS:
            mask = a["snr_db"].isna() if np.isnan(level) else a["snr_db"] == level
            ha, hb = a.loc[mask, "hit"].astype(bool), b.loc[mask, "hit"].astype(bool)
            n, only_a, only_b = mask.sum(), int((ha & ~hb).sum()), int((~ha & hb).sum())
            d = (only_b - only_a) / n
            se = np.sqrt(max(only_a + only_b - (only_b - only_a) ** 2 / n, 0)) / n
            diffs.append(100 * d)
            half.append(100 * 1.96 * se)
        pos = x + (k - (len(others) - 1) / 2) * width
        axes[1].bar(pos, diffs, width, color=color, label=label)
        axes[1].errorbar(pos, diffs, yerr=half, fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2)
    axes[1].axhline(0, color="#0b0b0b", linewidth=1)
    axes[1].set_ylabel("Recall@1 minus A's (points)")
    style(axes[1], "b. Recall@1 against A (above 0: better than A; bars: 95% interval)")
    for ax in axes:
        ax.set_xticks(x, LEVEL_NAMES)
        ax.set_xlabel("Signal-to-noise ratio (dB)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(FIGURES / "recall5_and_gap_to_A.png")
    plt.close(fig)


def accuracy_vs_cost(queries, systems):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained", sharey=True)
    # The four CNNs have the same index size: spread them a little sideways so all four stay visible.
    dodge = {"cnn_run3": 0.92, "cnn_run3_triplet": 0.96, "cnn_run1": 1.0, "cnn_run2": 1.04}
    for name, label, color, *_ in SYSTEMS:
        q = queries[name]
        memory = float(systems[name]["memory_bytes"]) / 1e6 / (float(systems[name]["audio_s"]) / 3600)
        memory *= dodge.get(name, 1.0)
        latency = 1000 * q["time_total_s"].median()
        heavy, mild = 100 * at_levels(q, HEAVY)["hit"].mean(), 100 * at_levels(q, MILD)["hit"].mean()
        for ax, xv in [(axes[0], memory), (axes[1], latency)]:
            ax.plot([xv, xv], [heavy, mild], color=color, linewidth=1.2, alpha=0.6)
            ax.plot(xv, mild, "o", markerfacecolor="white", markeredgecolor=color, markersize=9, markeredgewidth=2)
            ax.plot(xv, heavy, "o", color=color, markersize=9, label=label)
    axes[0].set_xscale("log")
    axes[0].set_xticks([3, 5, 10, 20, 30], ["3", "5", "10", "20", "30"])
    axes[0].set_xlabel("Index memory (MB per hour of audio, log scale)")
    axes[1].set_xlabel("Median time per query (ms, 1 CPU thread)")
    axes[0].set_ylabel("Recall@1 (%)")
    style(axes[0], "a. Accuracy against memory")
    style(axes[1], "b. Accuracy against speed")
    axes[0].text(0.30, 0.55, "hollow: mean of 10, 5, 0 dB\nfilled: mean of −5, −10 dB\n"
                             "the four CNNs all use 3.6 MB/h\n(spread sideways to stay visible)",
                 transform=axes[0].transAxes, va="center", fontsize=8.5, color=TEXT_SECONDARY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(FIGURES / "accuracy_vs_cost.png")
    plt.close(fig)


def validation_vs_test(summary):
    x = np.arange(len(LEVELS))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained", sharey=True)
    for name, label, color, line, _ in SYSTEMS:
        val = pd.concat([pd.read_csv(ROOT / "results" / f"{name}_val_summary.csv"),
                         pd.read_csv(ROOT / "results" / f"{name}_val_hard_summary.csv")]).set_index("snr")
        val = val.loc[level_of(LEVELS)]
        for ax, column in zip(axes, ["recall_at_1", "position_accuracy"]):
            ax.plot(x, 100 * (rates(summary, name, column) - val[column].to_numpy()), line, color=color, marker="o",
                    linewidth=2, label=label)
    for ax, title in zip(axes, ["a. Recall@1, test minus validation", "b. Position accuracy, test minus validation"]):
        ax.axhline(0, color="#0b0b0b", linewidth=1)
        ax.set_xticks(x, LEVEL_NAMES)
        ax.set_xlabel("Signal-to-noise ratio (dB)")
        style(ax, title)
    axes[0].set_ylabel("Points (test: 200 new songs, new noise)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(FIGURES / "validation_vs_test.png")
    plt.close(fig)


def scorecard(summary, queries, systems):
    columns = [  # header, higher is better, format
        ("Recall@1\nmean of 6 levels", True, "{:.1f}%"),
        ("Recall@1\nat −10 dB", True, "{:.1f}%"),
        ("Position\nmean of 6 levels", True, "{:.1f}%"),
        ("Recall@5\nmean of 6 levels", True, "{:.1f}%"),
        ("Index memory\n(MB per hour)", False, "{:.1f}"),
        ("Time per query\n(ms, median)", False, "{:.1f}"),
        ("Index build\n(s, 200 songs)", False, "{:.0f}"),
    ]
    rows = []
    for name, *_ in SYSTEMS:
        q, info = queries[name], systems[name]
        rows.append([100 * rates(summary, name, "recall_at_1").mean(), 100 * rates(summary, name, "recall_at_1")[-1],
                     100 * rates(summary, name, "position_accuracy").mean(),
                     100 * rates(summary, name, "recall_at_5").mean(),
                     float(info["memory_bytes"]) / 1e6 / (float(info["audio_s"]) / 3600),
                     1000 * q["time_total_s"].median(), float(info["build_s"])])
    values = np.array(rows)
    shade = np.zeros_like(values)
    for j, (_, higher, _) in enumerate(columns):
        col = values[:, j]
        span = col.max() - col.min()
        shade[:, j] = 0.5 if span == 0 else ((col - col.min()) / span if higher else (col.max() - col) / span)
    fig, ax = plt.subplots(figsize=(13, 4.6), layout="constrained")
    ax.imshow(shade, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "score", ["#f3e3dc", "#fbfaf7", "#d4e5f7", "#86b6ef"]), aspect="auto", vmin=0, vmax=1)
    for i in range(values.shape[0]):
        for j, (_, _, fmt) in enumerate(columns):
            ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=11,
                    fontweight="bold" if shade[i, j] == 1 else "normal")
    ax.set_xticks(range(len(columns)), [c[0] for c in columns], fontsize=9.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(SYSTEMS)), [SHORT[n] for n, *_ in SYSTEMS], fontsize=10.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(SYSTEMS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.grid(which="major", visible=False)
    ax.set_xlabel("Colour: blue = better, red = worse, within each column; bold = best. "
                  "CNNs also carry 58.7 MB of weights.", fontsize=9, color=TEXT_SECONDARY)
    fig.savefig(FIGURES / "scorecard.png")
    plt.close(fig)
    table = pd.DataFrame(values, index=[SHORT[n] for n, *_ in SYSTEMS],
                         columns=[c[0].replace("\n", " ") for c in columns]).round(2)
    table.to_csv(OUT / "scorecard.csv")
    print(table.to_string().replace("−", "-"))  # the Windows console cannot print U+2212


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary, queries, systems = load()
    recall5_and_gap(summary, queries)
    accuracy_vs_cost(queries, systems)
    validation_vs_test(summary)
    scorecard(summary, queries, systems)
    print(f"figures -> {FIGURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
