"""Figures for the Shazam sweep (tune_shazam.py) and the latency / memory comparison.

    python src/plots_tuning.py   -> figures/shazam_tuning/
"""
from pathlib import Path

import numpy as np
import pandas as pd

from plots import BLUE, GRID, ORANGE, TEXT, TEXT_SECONDARY, plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "shazam_tuning"
FAINT = "#b5b3ad"


def system_row(name):
    q = pd.read_csv(ROOT / "results" / f"{name}_val_queries.csv")
    info = pd.read_csv(ROOT / "results" / f"{name}_val_system.csv", index_col=0)["value"]
    hours = float(info["audio_s"]) / 3600
    return {"selection": q[q["snr_db"].isin([5.0, 0.0])]["hit"].mean(),
            "mb_per_hour": float(info["memory_bytes"]) / 1e6 / hours,
            "latency_ms": 1000 * q["time_total_s"].median()}


def tradeoff():
    t = pd.read_csv(ROOT / "results" / "shazam_tuning" / "tuning.csv").drop_duplicates("config")
    t = t.sort_values("mb_per_hour")
    front = t[t["selection"] >= t["selection"].cummax()]  # best score at or below each index size
    cnn, untuned = system_row("cnn_run1"), t[t["config"] == "defaults"].iloc[0]
    best = t[(t["PEAK_TIME_RADIUS"] == 2) & (t["PEAK_FREQ_RADIUS"] == 4) & (t["group"] == "peaks")].iloc[0]
    combined = t[t["group"] == "combined"].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    ax = axes[0]
    ax.scatter(t["mb_per_hour"], 100 * t["selection"], s=18, color=FAINT, label="Shazam, one setting of the sweep")
    ax.step(front["mb_per_hour"], 100 * front["selection"], where="post", color=BLUE, linewidth=1.8,
            label="Shazam, best score within that index size")
    ax.scatter([cnn["mb_per_hour"]], [100 * cnn["selection"]], s=110, marker="*", color=ORANGE, zorder=5,
               label="CNN run 1")
    for row, text, dy in ((untuned, "untuned", -3.5), (best, "peak box ±2 × ±4", -4.5),
                          (combined, "all groups' best", 2)):
        ax.scatter([row["mb_per_hour"]], [100 * row["selection"]], s=40, color=BLUE, zorder=4)
        ax.annotate(f"{text}\n{100 * row['selection']:.1f}%, {row['mb_per_hour']:.1f} MB/h",
                    (row["mb_per_hour"], 100 * row["selection"]), xytext=(4, dy * 6), textcoords="offset points",
                    fontsize=8, color=TEXT)
    ax.annotate(f"CNN: {100 * cnn['selection']:.1f}%, {cnn['mb_per_hour']:.1f} MB/h",
                (cnn["mb_per_hour"], 100 * cnn["selection"]), xytext=(-10, 12), textcoords="offset points",
                fontsize=8, color=ORANGE, ha="right")
    ax.set_xscale("log")
    ax.set_xlabel("Index size (MB per hour of audio, log scale)")
    ax.set_ylabel("Mean recall@1 at 5 and 0 dB (%)")
    ax.set_ylim(55, 97)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title(f"Shazam sweep: {len(t)} settings, same 2,000 validation queries", loc="left")

    ax = axes[1]
    ax.scatter(t["latency_median_ms"], 100 * t["selection"], s=18, color=FAINT)
    ax.scatter([cnn["latency_ms"]], [100 * cnn["selection"]], s=110, marker="*", color=ORANGE, zorder=5)
    for row in (untuned, best, combined):
        ax.scatter([row["latency_median_ms"]], [100 * row["selection"]], s=40, color=BLUE, zorder=4)
    ax.annotate(f"CNN, 1 thread: {cnn['latency_ms']:.1f} ms", (cnn["latency_ms"], 100 * cnn["selection"]),
                xytext=(-10, 10), textcoords="offset points", fontsize=8, color=ORANGE, ha="right")
    ax.set_xscale("log")
    ax.set_xlabel("Median latency per query (ms, one CPU thread, log scale)")
    ax.set_ylim(55, 97)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Latency: every Shazam setting stays below the CNN's", loc="left")
    fig.suptitle("To match the CNN at 5 and 0 dB, Shazam needs an index about 8 times larger", x=0.01, ha="left",
                 fontsize=11)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "tradeoff_val.png")
    plt.close(fig)


def latency():
    """Median time per stage and index size of Shazam (untuned) and the CNN, same 2,000 queries."""
    systems = [("shazam_untuned", "Shazam (untuned)"), ("shazam", "Shazam (tuned, ±2 × ±4)"),
               ("cnn_run1", "CNN run 1, 1 thread"), ("cnn_run2", "CNN run 2, 1 thread"),
               ("cnn_run1_t6", "CNN run 1, 6 threads"), ("cnn_run2_t6", "CNN run 2, 6 threads")]
    stages = [("time_front_end_s", "Front end (log-mel)", BLUE), ("time_fingerprint_s", "Fingerprint: peaks + hashes / encoder", ORANGE),
              ("time_search_s", "Search in the index", TEXT_SECONDARY)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for i, (name, label) in enumerate(systems):
        q = pd.read_csv(ROOT / "results" / f"{name}_val_queries.csv")
        left = 0.0
        for column, stage, color in stages:
            m = 1000 * q[column].median()
            ax.barh(i, m, left=left, color=color, height=0.55, label=stage if i == 0 else None)
            left += m
        total = 1000 * q["time_total_s"]
        ax.text(left + 0.3, i, f"median {total.median():.1f} ms, 95th pct. {total.quantile(0.95):.1f} ms", va="center",
                fontsize=9, color=TEXT)
    ax.set_yticks(range(len(systems)), [label for _, label in systems])
    ax.invert_yaxis()
    ax.set_xlim(0, 34)
    ax.set_xlabel("Median time per query (ms), audio to ranking, MP3 decoding not counted")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.set_title("Latency per query, by stage (2,000 validation queries, AMD Ryzen 5 7535HS)", loc="left")

    ax = axes[1]
    sizes = []
    for name, label in systems[:4]:
        info = pd.read_csv(ROOT / "results" / f"{name}_val_system.csv", index_col=0)["value"]
        sizes.append((label.split(", 1 thread")[0], float(info["memory_bytes"]) / 1e6 / (float(info["audio_s"]) / 3600)))
    colors = [BLUE, BLUE, ORANGE, ORANGE]
    ax.barh(range(4), [s for _, s in sizes], color=colors, height=0.55)
    for i, (_, s) in enumerate(sizes):
        ax.text(s + 0.4, i, f"{s:.1f} MB/h", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(4), [n for n, _ in sizes])
    ax.invert_yaxis()
    ax.set_xlim(0, 36)
    ax.set_xlabel("Index size (MB per hour of indexed audio)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Index size (CNN weights not included)", loc="left")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "latency_memory_comparison_val.png")
    plt.close(fig)


def conclusions():
    """Left: the peak-box grid (score and index size). Right: how far each parameter group
    moves the score away from the initial values."""
    t = pd.read_csv(ROOT / "results" / "shazam_tuning" / "tuning.csv")
    initial = t[t["config"] == "defaults"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    peaks = t[t["group"] == "peaks"]
    rows, cols = sorted(peaks["PEAK_TIME_RADIUS"].unique()), sorted(peaks["PEAK_FREQ_RADIUS"].unique())
    grid = peaks.pivot_table(index="PEAK_TIME_RADIUS", columns="PEAK_FREQ_RADIUS", values="selection").loc[rows, cols]
    size = peaks.pivot_table(index="PEAK_TIME_RADIUS", columns="PEAK_FREQ_RADIUS", values="mb_per_hour").loc[rows, cols]
    image = ax.imshow(100 * grid.to_numpy(), cmap="Blues", vmin=55, vmax=95, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = 100 * grid.iloc[i, j]
            ax.text(j, i - 0.12, f"{v:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 76 else TEXT, fontweight="bold" if (rows[i], cols[j]) == (2, 4) else None)
            ax.text(j, i + 0.22, f"{size.iloc[i, j]:.0f} MB/h", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 76 else TEXT_SECONDARY)
    for (r, c), color, text in (((2, 4), ORANGE, "frozen"), ((5, 8), TEXT, "initial")):
        i, j = rows.index(r), cols.index(c)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=color, linewidth=2.5))
        ax.text(j + 0.47, i - 0.47, text, ha="right", va="top", fontsize=7, color=color, fontweight="bold")
    ax.set_xticks(range(len(cols)), [f"±{c:g}" for c in cols])
    ax.set_yticks(range(len(rows)), [f"±{r:g}" for r in rows])
    ax.set_xlabel("PEAK_FREQ_RADIUS (mel bands)")
    ax.set_ylabel("PEAK_TIME_RADIUS (frames of 32 ms)")
    ax.set_title("Peak box: score (%) and index size, other settings initial", loc="left")
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="Mean recall@1 at 5 and 0 dB (%)")

    ax = axes[1]
    groups = [("peaks", "Peak box\n(time × frequency radius)"), ("pairs", "Pairing\n(fan-out, zone length, zone height)"),
              ("offset", "Offset tolerance"), ("range", "Peak range (dB)")]
    for y, (group, label) in enumerate(groups):
        rows_g = t[t["group"] == group]
        lo, hi = rows_g["selection"].min(), rows_g["selection"].max()
        best = rows_g.loc[rows_g["selection"].idxmax()]
        ax.plot([100 * lo, 100 * hi], [y, y], color=FAINT, linewidth=6, solid_capstyle="round")
        ax.scatter([100 * hi], [y], s=60, color=BLUE, zorder=3)
        gain = 100 * (hi - initial["selection"])
        ax.text(100 * hi + 1.8, y, f"+{gain:.1f} pts, index ×{best['mb_per_hour'] / initial['mb_per_hour']:.1f}",
                va="center", fontsize=8.5, color=TEXT)
        ax.text(100 * lo - 0.8, y, f"{len(rows_g)} settings", va="center", ha="right", fontsize=7.5, color=TEXT_SECONDARY)
    ax.axvline(100 * initial["selection"], color=TEXT, linestyle="--", linewidth=1)
    ax.text(100 * initial["selection"], -0.62, f" initial {100 * initial['selection']:.1f}%", fontsize=8,
            color=TEXT, va="center")
    ax.set_yticks(range(len(groups)), [label for _, label in groups], fontsize=9)
    ax.set_ylim(len(groups) - 0.5, -0.85)
    ax.set_xlim(45, 107)
    ax.set_xlabel("Mean recall@1 at 5 and 0 dB (%): worst to best setting (dot)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Each group varied alone from the initial values", loc="left")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "sweep_conclusions_val.png")
    plt.close(fig)


def harder():
    """All systems from clean to -10 dB: validation queries plus the harder set (same excerpts and noise)."""
    systems = [("shazam_untuned", "Shazam (untuned)", "#8a8984", "--"), ("shazam", "Shazam (tuned, ±2 × ±4)", "#4d4c48", "-"),
               ("cnn_run1", "CNN run 1 (trained 0 to 10 dB)", BLUE, "-"), ("cnn_run2", "CNN run 2 (trained −5 to 10 dB)", ORANGE, "-")]
    levels = [("clean", np.nan), ("10", 10.0), ("5", 5.0), ("0", 0.0), ("−5", -5.0), ("−10", -10.0)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    for name, label, color, style in systems:
        q = pd.concat([pd.read_csv(ROOT / "results" / f"{name}_val_queries.csv"),
                       pd.read_csv(ROOT / "results" / f"{name}_val_hard_queries.csv")])
        key = q["snr_db"].fillna(np.inf)
        for ax, column in zip(axes, ("hit", "position_hit")):
            y = [100 * q.loc[key == (np.inf if np.isnan(v) else v), column].mean() for _, v in levels]
            ax.plot(range(len(levels)), y, style, color=color, linewidth=2, marker="o", markersize=5, label=label)
            if column == "hit":
                ax.text(len(levels) - 1 + 0.08, y[-1], f"{y[-1]:.1f}", va="center", fontsize=8.5, color=color)
            else:
                ax.text(len(levels) - 1 + 0.08, y[-1], f"{y[-1]:.1f}", va="center", fontsize=8.5, color=color)
    for ax, title in zip(axes, ("a. Recall@1: right song ranked first (%)",
                                "b. Position: right song and start within ±0.5 s (%)")):
        ax.axvspan(3.5, 5.4, color=GRID, alpha=0.5, zorder=0)
        ax.text(4.5, 101, "harder set (new)", ha="center", va="bottom", fontsize=8.5, color=TEXT_SECONDARY)
        ax.set_xticks(range(len(levels)), [l for l, _ in levels])
        ax.set_xlim(-0.3, 5.6)
        ax.set_ylim(35, 106)
        ax.set_xlabel("SNR of the query (dB); at −10 dB the noise is about 3× louder than the music")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8.5)
    out = ROOT / "figures" / "harder_queries"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "all_systems_clean_to_minus10.png")
    plt.close(fig)


SYSTEMS = [("shazam_untuned", "Shazam (untuned)", "#8a8984"), ("shazam", "Shazam (tuned, ±2 × ±4)", "#4d4c48"),
           ("cnn_run1", "CNN run 1", BLUE), ("cnn_run2", "CNN run 2", ORANGE)]


def _all_noisy(name):
    """Every noisy query of a system: validation (10/5/0 dB) and the harder set (-5/-10 dB)."""
    from plots_identification import _esc50_group
    q = pd.concat([pd.read_csv(ROOT / "results" / f"{name}_val_queries.csv"),
                   pd.read_csv(ROOT / "results" / f"{name}_val_hard_queries.csv")])
    q = q[q["snr_db"].notna()].copy()
    q["group"] = q["noise_category"].map(_esc50_group(q))
    q["band"] = np.where(q["snr_db"] >= 0, "10, 5 and 0 dB", "−5 and −10 dB")
    return q


def noise_types():
    """Recall@1 per ESC-50 noise group for every system (figure), and per noise class (table)."""
    from plots_identification import ESC50_GROUPS, _wilson
    data = {name: _all_noisy(name) for name, _, _ in SYSTEMS}
    order = (data["cnn_run1"].groupby("group")["hit"].mean().sort_values(ascending=False).index.tolist())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", sharey=True)
    width = 0.2
    for ax, band in zip(axes, ["10, 5 and 0 dB", "−5 and −10 dB"]):
        for i, (name, label, color) in enumerate(SYSTEMS):
            q = data[name][data[name]["band"] == band]
            stats = q.groupby("group")["hit"].agg(["sum", "count"]).loc[order]
            rate = stats["sum"] / stats["count"]
            low, high = zip(*(_wilson(s, c) for s, c in zip(stats["sum"], stats["count"])))
            x = np.arange(len(order)) + (i - 1.5) * width
            ax.bar(x, 100 * rate, width * 0.92, color=color, label=label, zorder=2)
            ax.errorbar(x, 100 * rate, yerr=[100 * (rate - np.array(low)).clip(lower=0),
                                              100 * (np.array(high) - rate).clip(lower=0)],
                        fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=1.5, zorder=3)
            for xi, v in zip(x, rate):
                ax.text(xi, 2, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=7, color="white", rotation=90)
        n = data["cnn_run1"][data["cnn_run1"]["band"] == band].groupby("group").size().loc[order]
        ax.set_xticks(np.arange(len(order)), [f"{g}\n({k} queries)" for g, k in zip(order, n)], fontsize=8.5)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"Noise at {band}", loc="left")
    axes[0].set_ylabel("Recall@1 (%), error bars: 95% interval")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False, fontsize=9.5)
    out = ROOT / "figures" / "noise_types"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "recall_by_noise_group.png")
    plt.close(fig)

    # Per class, for the report's appendix (about 10 excerpts per class: indicative only).
    rows = []
    for name, label, _ in SYSTEMS:
        q = data[name]
        t = q.groupby(["group", "noise_category", "band"])["hit"].agg(["mean", "count"]).reset_index()
        rows.append(t.assign(system=label))
    table = pd.concat(rows).pivot_table(index=["group", "noise_category", "band"], columns="system", values="mean")
    counts = data["cnn_run1"].groupby(["group", "noise_category", "band"]).size().rename("queries")
    table = (100 * table[[label for _, label, _ in SYSTEMS]]).round(1).join(counts)
    table.to_csv(ROOT / "results" / "recall_by_noise_class.csv")


if __name__ == "__main__":
    noise_types()
    harder()
    tradeoff()
    latency()
    conclusions()
    print(f"figures in {OUT.relative_to(ROOT)}")
