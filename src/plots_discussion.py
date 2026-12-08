"""Figures for the discussion slides: why tuned Shazam keeps up with the CNN, and why it
finds the position in the song more often. Everything is read from existing results
(validation and harder query sets); the position check also reads the validation songs.

    python src/plots_discussion.py   -> figures/discussion/, results/position_errors.csv
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from plots import BLUE, GRID, ORANGE, TEXT, TEXT_SECONDARY, plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "discussion"
SHAZAM, SHAZAM_TUNED, FAINT = "#8a8984", "#4d4c48", "#b5b3ad"
FAR_S = 1.0  # a position error above this means another moment of the song, not a neighbouring index point


def _queries(name):
    return pd.concat([pd.read_csv(ROOT / "results" / f"{name}_val_queries.csv"),
                      pd.read_csv(ROOT / "results" / f"{name}_val_hard_queries.csv")], ignore_index=True)


def _style(ax, title):
    ax.set_title(title, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ---------- the CNN's training, against the paper's ----------

def training_scale():
    """Left: our training against Chang et al. (2021). Right: what the paper measured each ingredient to be worth."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    rows = [("Training songs", 700, 10_000, ""), ("Hours of training music", 5.8, 70, " h"),
            ("Hours of training noise", 1.7, 5.3, " h"), ("Batch (crops)", 128, 640, ""), ("Epochs", 60, 100, "")]
    for i, (label, ours, paper, unit) in enumerate(rows):
        ax.barh(i - 0.18, ours / paper * 100, 0.34, color=BLUE)
        ax.barh(i + 0.18, 100, 0.34, color=FAINT)
        ax.text(ours / paper * 100 + 1.5, i - 0.18, f"{ours:,g}{unit}", va="center", fontsize=9, color=TEXT)
        ax.text(101.5, i + 0.18, f"{paper:,g}{unit}", va="center", fontsize=9, color=TEXT_SECONDARY)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 125)
    ax.set_xlabel("Ours, as % of the paper's")
    _style(ax, "a. Training scale: ours (blue) against Chang et al. (grey)")

    ax = axes[1]
    effects = [("Batch 640 → 120 crops (paper)", -6.3, FAINT), ("10× more training songs (paper, d = 64)", 3.7, FAINT),
               ("Training noise down to −5 dB (ours, at −10 dB)", 5.0, ORANGE)]
    for i, (label, value, color) in enumerate(effects):
        ax.barh(i, value, 0.55, color=color)
        ax.text(value + (0.25 if value > 0 else -0.25), i, f"{value:+.1f}", va="center",
                ha="left" if value > 0 else "right", fontsize=9.5, color=TEXT)
    ax.axvline(0, color=TEXT, linewidth=1)
    ax.set_yticks(range(len(effects)), [e[0] for e in effects], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(-10, 8)
    ax.set_xlabel("Change in top-1 hit rate on 1 s queries (points)")
    _style(ax, "b. What each ingredient is worth on 1 s queries")
    _save(fig, "cnn_training_vs_paper.png")


# ---------- chance matches: why the small database helps tuned Shazam ----------

def chance_matches():
    """Right song's score against the best wrong song's, untuned and tuned Shazam, by noise level."""
    levels = [("clean", None), ("10 dB", 10.0), ("5 dB", 5.0), ("0 dB", 0.0), ("−5 dB", -5.0), ("−10 dB", -10.0)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    for ax, (name, label) in zip(axes, [("shazam_untuned", "a. Untuned Shazam (±5 × ±8): 4.1 MB/h"),
                                        ("shazam", "b. Tuned Shazam (±2 × ±4): 28.9 MB/h")]):
        q = _queries(name)
        key = q["snr_db"].fillna(np.inf)
        right = [q.loc[key == (np.inf if v is None else v), "true_score"] for _, v in levels]
        wrong = [q.loc[key == (np.inf if v is None else v), "best_wrong_score"] for _, v in levels]
        x = np.arange(len(levels))
        for values, dx, color, text in ((right, -0.18, SHAZAM_TUNED, "right song"), (wrong, 0.18, ORANGE, "best wrong song")):
            med = [v.median() for v in values]
            lo = [v.quantile(0.25) for v in values]
            hi = [v.quantile(0.75) for v in values]
            ax.bar(x + dx, med, 0.34, color=color, label=f"{text} (median, bar: middle half)")
            ax.errorbar(x + dx, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt="none", ecolor=TEXT,
                        elinewidth=0.8, capsize=2)
            for xi, m in zip(x + dx, med):
                ax.text(xi, 1.08, f"{m:.0f}", ha="center", va="bottom", fontsize=8.5, color="white", weight="bold")
        ax.set_yscale("log")
        ax.set_ylim(1, 1000)
        ax.set_xticks(x, [l for l, _ in levels])
        ax.set_ylabel("Matching hashes at the best offset (log)")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(label, loc="left")
    axes[0].legend(frameon=False, loc="upper right", fontsize=8.5)
    _save(fig, "shazam_chance_matches.png")


# ---------- position ----------

def position_table():
    """Every query whose song is right, with its position error and, when the error is above
    FAR_S, the similarity between the true and the chosen moment of the clean song."""
    from features import log_mel
    from queries import cached_audio

    songs = pd.read_csv(ROOT / "splits" / "val.csv").set_index("track_id")
    audio = lru_cache(maxsize=None)(lambda track: cached_audio(songs.loc[track, "path"]))

    def segment(track, start):
        a = audio(track)
        s = int(round(max(start, 0) * 8000))
        x = a[s : s + 8000]
        x = np.pad(x, (0, 8000 - len(x)))
        m = log_mel(x)
        m = m - m.mean()
        return m.ravel() / (np.linalg.norm(m) + 1e-9)

    rows = []
    for name in ["shazam", "cnn_run1", "cnn_run2"]:
        q = _queries(name)
        q = q[q["hit"]].copy()
        q["error_s"] = q["estimated_start_s"] - q["true_start_s"]
        q["similarity"] = [float(segment(r.track_id, r.true_start_s) @ segment(r.track_id, r.estimated_start_s))
                           if abs(r.error_s) > FAR_S else np.nan for r in q.itertuples()]
        rows.append(q.assign(system=name)[["system", "query_id", "excerpt_id", "track_id", "genre", "snr_db",
                                           "true_start_s", "estimated_start_s", "error_s", "similarity"]])
    # Reference: two random moments of the same song, more than FAR_S apart.
    rng = np.random.default_rng(0)
    reference = []
    for track in songs.index:
        length = len(audio(track)) / 8000 - 1
        for _ in range(5):
            t1, t2 = rng.uniform(0, length, 2)
            if abs(t1 - t2) > FAR_S:
                reference.append(float(segment(track, t1) @ segment(track, t2)))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(ROOT / "results" / "position_errors.csv", index=False)
    pd.Series(reference, name="similarity").to_csv(ROOT / "results" / "position_reference_similarity.csv", index=False)
    return table, np.array(reference)


def position_figures(table, reference):
    systems = [("shazam", "Shazam (tuned)", SHAZAM_TUNED), ("cnn_run1", "CNN run 1", BLUE), ("cnn_run2", "CNN run 2", ORANGE)]

    # 1. How far off the estimated start is, when the song is right.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    bins = np.logspace(-3, np.log10(30), 50)
    for name, label, color in systems:
        error = table.loc[table["system"] == name, "error_s"].abs().clip(lower=1e-3)
        ax.hist(error, bins=bins, histtype="step", linewidth=2, color=color,
                label=f"{label}: median {1000 * error.median():.0f} ms")
    for x, text, y in ((0.25, "0.25 s: half the\nCNN's index step", 0.99), (0.5, "0.5 s: tolerance", 0.84),
                       (FAR_S, "1 s: another moment", 0.76)):
        ax.axvline(x, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
        ax.text(x * 1.06, y, text, transform=ax.get_xaxis_transform(), va="top", fontsize=7.5, color=TEXT_SECONDARY)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("|Estimated start − true start| (s, log), queries with the right song, all noise levels")
    ax.set_ylabel("Queries (log)")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("a. Position error when the song is right", loc="left")

    ax = axes[1]
    for i, (name, label, color) in enumerate(systems):
        error = table.loc[table["system"] == name, "error_s"].abs()
        near = int(((error > 0.5) & (error <= FAR_S)).sum())
        far = int((error > FAR_S).sum())
        ax.barh(i - 0.17, near, 0.32, color=FAINT, label="0.5 to 1 s off (neighbouring index point)" if i == 0 else None)
        ax.barh(i + 0.17, far, 0.32, color=color, label=None)
        ax.text(near + 3, i - 0.17, str(near), va="center", fontsize=9, color=TEXT)
        ax.text(far + 3, i + 0.17, f"{far}: another moment (> 1 s off)", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(systems)), [s[1] for s in systems])
    ax.invert_yaxis()
    ax.set_xlim(0, 400)
    ax.set_xlabel("Queries with the right song but the wrong position (of 3,000)")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    _style(ax, "b. Why the position is wrong")
    _save(fig, "position_errors.png")

    # 2. Is the wrong moment a repeat of the true one?
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    bins = np.linspace(-0.2, 1, 37)
    ax.hist(reference, bins=bins, density=True, color=FAINT, label=f"two random moments of a song (median {np.median(reference):.2f})")
    for name, label, color in systems:
        s = table.loc[(table["system"] == name) & table["similarity"].notna(), "similarity"]
        ax.hist(s, bins=bins, density=True, histtype="step", linewidth=2, color=color,
                label=f"{label}: true vs. chosen moment (median {s.median():.2f})")
    ax.axvline(0.8, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    ax.text(0.81, 0.97, "near-identical", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlabel("Similarity of the two clean 1 s log-mel spectrograms (cosine, mean removed)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("a. How alike the true and the chosen moment are (errors > 1 s)", loc="left")

    ax = axes[1]
    genres = sorted(table["genre"].unique())
    far = table[table["error_s"].abs() > FAR_S]
    counts = far.groupby(["genre", "system"]).size().unstack(fill_value=0).reindex(genres, fill_value=0)
    order = counts.sum(axis=1).sort_values(ascending=False).index
    for i, (name, label, color) in enumerate(systems):
        ax.barh(np.arange(len(order)) + (i - 1) * 0.27, counts.loc[order, name], 0.25, color=color, label=label)
    ax.set_yticks(np.arange(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlabel("Queries with another moment chosen (> 1 s off)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    _style(ax, "b. By genre (12–13 validation songs each)")
    _save(fig, "position_repeats.png")


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)


if __name__ == "__main__":
    training_scale()
    chance_matches()
    position_figures(*position_table())
    print(f"figures in {OUT.relative_to(ROOT)}")
