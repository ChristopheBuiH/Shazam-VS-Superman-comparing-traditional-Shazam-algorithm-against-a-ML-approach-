"""Figures for the identification systems: how Shazam works, the evaluation
protocol, and the results of one evaluation run."""
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from plots import BLUE, GRID, ORANGE, SEQUENTIAL, TEXT, TEXT_SECONDARY, _frequency_axis, plt

FAINT = "#b5b3ad"
SNR_ORDER = ["-10 dB", "-5 dB", "0 dB", "5 dB", "10 dB", "clean"]
# ESC-50 class numbers 0-49 come in five groups of ten.
ESC50_GROUPS = ["Animals", "Natural soundscapes", "Human, non-speech", "Domestic", "Urban"]


# ---------- how Shazam works ----------

def shazam_pipeline(index, song_audio, track_id, query_audio, query_start_s, snr_label, out_file):
    """The object at every step, for one validation song and one noisy query of it."""
    from shazam import (FAN_OUT, FRAME_S, OFFSET_TOLERANCE, TARGET_MAX_DF, TARGET_MAX_DT, TARGET_MIN_DT,
                        fingerprint)

    _, _, frames, bands, spectrogram = fingerprint(song_audio)
    q_hashes, q_anchors, q_frames, q_bands, q_spectrogram = fingerprint(query_audio)
    songs, offsets, query_times, song_times = index.matches(q_hashes, q_anchors)
    song_number = int(np.flatnonzero(index.track_ids == track_id)[0])
    result = index.identify(query_audio)
    wrong = [t for t in result["ranking"] if t != track_id][0]
    wrong_number = int(np.flatnonzero(index.track_ids == wrong)[0])

    fig = plt.figure(figsize=(13, 15), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[1.1, 1.1, 1.1, 1])

    # 1. Song spectrogram and its peaks, around the query position.
    ax = fig.add_subplot(grid[0, :])
    window = (max(0.0, query_start_s - 3), query_start_s + 4)
    first, last = int(window[0] / FRAME_S), int(window[1] / FRAME_S)
    ax.imshow(spectrogram[:, first:last], origin="lower", aspect="auto", cmap=SEQUENTIAL,
              extent=[first * FRAME_S, last * FRAME_S, -0.5, spectrogram.shape[0] - 0.5])
    shown = (frames >= first) & (frames < last)
    ax.scatter(frames[shown] * FRAME_S, bands[shown], s=14, color=ORANGE, edgecolor="white", linewidth=0.5,
               zorder=3)
    ax.add_patch(Rectangle((query_start_s, -0.5), 1, spectrogram.shape[0], fill=False, edgecolor=TEXT,
                           linewidth=1.5, linestyle="--"))
    ax.text(query_start_s + 0.02, spectrogram.shape[0] - 6, "where the query\nwas cut", va="top", fontsize=8,
            color=TEXT)
    _frequency_axis(ax)
    ax.set_xlabel("Time in the song (s)")
    ax.set_title(f"1. Indexing a song (track {track_id}): log-mel spectrogram (shared front end) and its peaks "
                 f"(orange)\n{len(frames) / (len(song_audio) / 8000):.0f} peaks per second on average; "
                 f"everything else is thrown away", loc="left")

    # 2. One anchor, its target zone and its pairs.
    ax = fig.add_subplot(grid[1, 0])
    near = np.flatnonzero((frames >= int(query_start_s / FRAME_S)) & (frames < last))
    anchor = near[np.argmax([np.sum((frames > frames[i]) & (frames <= frames[i] + TARGET_MAX_DT)
                                    & (np.abs(bands - bands[i]) <= TARGET_MAX_DF)) for i in near])]
    t0, f0 = frames[anchor], bands[anchor]
    span = (t0 - 8, t0 + TARGET_MAX_DT + 8)
    lo_band, hi_band = max(0, f0 - TARGET_MAX_DF - 20), min(255, f0 + TARGET_MAX_DF + 20)
    ax.imshow(spectrogram[lo_band : hi_band + 1, span[0] : span[1]], origin="lower", aspect="auto",
              cmap=SEQUENTIAL, alpha=0.6, extent=[span[0] - 0.5, span[1] - 0.5, lo_band - 0.5, hi_band + 0.5])
    in_view = (frames >= span[0]) & (frames < span[1]) & (bands >= lo_band) & (bands <= hi_band)
    ax.scatter(frames[in_view], bands[in_view], s=18, color=FAINT, zorder=3)
    ax.add_patch(Rectangle((t0 + TARGET_MIN_DT - 0.5, f0 - TARGET_MAX_DF - 0.5), TARGET_MAX_DT - TARGET_MIN_DT + 1,
                           2 * TARGET_MAX_DF + 1, fill=False, edgecolor=BLUE, linewidth=1.5))
    zone = np.flatnonzero((frames >= t0 + TARGET_MIN_DT) & (frames <= t0 + TARGET_MAX_DT)
                          & (np.abs(bands - f0) <= TARGET_MAX_DF))[:FAN_OUT]
    for j in zone:
        ax.plot([t0, frames[j]], [f0, bands[j]], color=BLUE, linewidth=1, zorder=2)
    ax.scatter(frames[zone], bands[zone], s=22, color=BLUE, zorder=4)
    ax.scatter([t0], [f0], s=60, color=ORANGE, edgecolor=TEXT, zorder=5)
    example = zone[0]
    ax.annotate(f"hash = (band {f0}, band {bands[example]}, gap {frames[example] - t0} frames)\n"
                f"stored with: song {track_id}, time {t0 * FRAME_S:.2f} s",
                (frames[example], bands[example]), (0.02, 0.97), textcoords="axes fraction", va="top", fontsize=8,
                arrowprops=dict(arrowstyle="->", color=TEXT, linewidth=0.8))
    ax.set_xlabel("Frame (32 ms each)")
    ax.set_ylabel("Mel band")
    ax.set_title(f"2. Pairing: the anchor (orange) is paired with up to {FAN_OUT} peaks of its\n"
                 f"target zone (blue box: {TARGET_MIN_DT}–{TARGET_MAX_DT} frames later, ±{TARGET_MAX_DF} bands). "
                 f"Each pair = one hash", loc="left")

    # 3. The query: same steps on the noisy excerpt.
    ax = fig.add_subplot(grid[1, 1])
    seconds = q_spectrogram.shape[1] * FRAME_S
    ax.imshow(q_spectrogram, origin="lower", aspect="auto", cmap=SEQUENTIAL,
              extent=[0, seconds, -0.5, q_spectrogram.shape[0] - 0.5])
    ax.scatter(q_frames * FRAME_S, q_bands, s=14, color=ORANGE, edgecolor="white", linewidth=0.5, zorder=3)
    _frequency_axis(ax)
    ax.set_xlabel("Time in the query (s)")
    ax.set_title(f"3. The query: 1 s of the song with noise at {snr_label}\nSame front end, same peaks and "
                 f"pairs: {len(q_frames)} peaks, {len(q_hashes)} hashes", loc="left")

    # Score of a song at every offset: matches summed over ±OFFSET_TOLERANCE frames.
    k = 2 * OFFSET_TOLERANCE + 1
    offset_axis = np.arange(-q_spectrogram.shape[1], index.max_time + 1)

    def score_curve(number):
        counts = np.bincount(offsets[songs == number] - offset_axis[0], minlength=len(offset_axis))
        return np.convolve(counts, np.ones(k, int), mode="same")

    rank = {t: r for r, t in enumerate(result["ranking"])}
    curves = {number: score_curve(number) for number in (song_number, wrong_number)}

    # 4. Matches in time: the right song's true matches line up on one diagonal.
    for column, (number, label, color) in enumerate(((song_number, f"right song ({track_id})", BLUE),
                                                     (wrong_number, f"best wrong song ({wrong})", ORANGE))):
        ax = fig.add_subplot(grid[2, column])
        mine = songs == number
        best = offset_axis[np.argmax(curves[number])]
        aligned = mine & (np.abs(offsets - best) <= OFFSET_TOLERANCE)
        ax.scatter(query_times[mine & ~aligned] * FRAME_S, song_times[mine & ~aligned] * FRAME_S, s=12,
                   color=FAINT, label="other matches")
        ax.scatter(query_times[aligned] * FRAME_S, song_times[aligned] * FRAME_S, s=30, color=color, zorder=3,
                   label=f"matches at its best offset ({aligned.sum()})")
        ax.plot([0, 1], [best * FRAME_S, best * FRAME_S + 1], color=color, linewidth=1, linestyle="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 30)
        ax.set_xlabel("Time of the hash in the query (s)")
        ax.set_ylabel("Time of the same hash in the song (s)")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right", fontsize=8)
        ax.set_title(f"4{'ab'[column]}. Query hashes found in the {label}: {mine.sum()}\n"
                     + (f"{aligned.sum()} lie on one line (song time = query time + {best * FRAME_S:.2f} s);\n"
                        "the rest are the same sounds repeated elsewhere in the song" if column == 0
                        else f"at most {aligned.sum()} share one offset: chance matches"), loc="left")

    # 5. The score at every offset.
    ax = fig.add_subplot(grid[3, :])
    for number, label, color in ((song_number, f"right song ({track_id})", BLUE),
                                 (wrong_number, f"best wrong song ({wrong})", ORANGE)):
        ax.step(offset_axis * FRAME_S, curves[number], where="mid", color=color, linewidth=1.3,
                label=f"{label}: score {result['scores'][rank[index.track_ids[number]]]}")
    ax.axvline(query_start_s, color=TEXT, linewidth=1, linestyle="--")
    ax.text(query_start_s + 0.2, 0.95, f"true start of the query: {query_start_s:.2f} s",
            transform=ax.get_xaxis_transform(), va="top", fontsize=8)
    ax.set_xlim(offset_axis[0] * FRAME_S, offset_axis[-1] * FRAME_S)
    ax.set_xlabel("Offset = song time − query time (s)")
    ax.set_ylabel(f"Matches within ±{OFFSET_TOLERANCE} frame")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"5. Score of a song = its highest count of matches at one offset (±{OFFSET_TOLERANCE} frame). "
                 f"The song with the highest score is the answer,\nand the offset of that peak is where the query "
                 f"starts in the song", loc="left")
    fig.savefig(out_file)
    plt.close(fig)


def protocol_diagram(out_file, songs=100, per_song=5, snr_levels=("clean", "10 dB", "5 dB", "0 dB"),
                     noise="noise_val (ESC-50 fold 4, 398 clips)"):
    """Boxes and arrows: how a system is evaluated on the validation songs."""
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, color=GRID):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="white",
                                    edgecolor=color, linewidth=1.6))
        ax.text(x + 0.12, y + h - 0.12, title, va="top", fontsize=10, fontweight="bold", color=TEXT)
        ax.text(x + 0.12, y + h - 0.45, body, va="top", fontsize=8.5, color=TEXT_SECONDARY, linespacing=1.4)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color=TEXT, linewidth=1.2))

    box(0.1, 3.3, 2.9, 1.7, f"{songs} validation songs", "clean, whole 30 s clips\nsplits/val.csv", BLUE)
    box(0.1, 0.3, 2.9, 2.6, f"{songs * per_song} excerpts",
        f"{per_song} per song, 1 s each,\none at a random start in each\nof {per_song} equal sections of the "
        "song\n(cover the whole song,\nnever overlap)", BLUE)
    box(3.5, 0.3, 2.9, 2.6, "Noise mixing", f"one random 1 s piece of\n{noise}\nper excerpt, mixed at\n"
        f"{', '.join(snr_levels)}:\nsame excerpt and noise at\nevery level", ORANGE)
    box(6.9, 0.3, 2.5, 2.6, f"{songs * per_song * len(snr_levels):,} queries",
        "queries/val.csv\n(recipes, rebuilt exactly\nby queries.load_query)\nfixed seed 6314")
    box(3.5, 3.3, 2.9, 1.7, "Index", "the system fingerprints\nevery song once\n→ memory, build time")
    box(6.9, 3.3, 2.5, 1.7, "Identify", "each query alone:\nrank all songs\n→ latency per query")
    box(9.9, 0.3, 3.0, 4.7, "Metrics", "per SNR level, 95% interval:\n\n• recall@1: right song\n  ranked first\n"
        "• position: right song and\n  start within ±0.5 s\n• recall@5\n\nper system:\n• index memory\n"
        "• latency (median, 95th pct.)", TEXT)
    arrow((3.0, 4.15), (3.5, 4.15))
    arrow((6.4, 4.15), (6.9, 4.15))
    arrow((3.0, 1.6), (3.5, 1.6))
    arrow((6.4, 1.6), (6.9, 1.6))
    arrow((8.15, 2.9), (8.15, 3.3))
    arrow((9.4, 4.15), (9.9, 4.15))
    arrow((1.55, 3.3), (1.55, 2.9))
    ax.text(1.65, 3.08, "cut from", fontsize=8, color=TEXT_SECONDARY, va="center")
    ax.set_title("Evaluation protocol on the validation set (the evaluation songs and test noise are not used "
                 "until the final run)", loc="left", fontsize=11)
    fig.savefig(out_file)
    plt.close(fig)


# ---------- results of one run ----------

def query_set_figure(queries, song_audio, query_audios, out_file):
    """One validation song: where its 5 excerpts are cut, and one excerpt at every SNR level.

    queries: the rows of one song (all excerpts, all levels); query_audios: the
    audio of its first excerpt, in the order of the rows of that excerpt."""
    from features import log_mel
    from shazam import FRAME_S, find_peaks
    fig = plt.figure(figsize=(13, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[0.8, 1])
    song = queries.iloc[0]
    excerpts = queries.drop_duplicates("excerpt_id")

    ax = fig.add_subplot(grid[0, :])
    spectrogram = log_mel(song_audio)
    seconds = spectrogram.shape[1] * FRAME_S
    ax.imshow(spectrogram, origin="lower", aspect="auto", cmap=SEQUENTIAL, extent=[0, seconds, -0.5, 255.5])
    edges = np.linspace(0, len(song_audio) / 8000, 6)
    for edge in edges[1:-1]:
        ax.axvline(edge, color=TEXT, linestyle="--", linewidth=1.2)
    for k, row in enumerate(excerpts.itertuples()):
        ax.add_patch(Rectangle((row.start_s, -0.5), row.length_s, 256, fill=False, edgecolor=ORANGE, linewidth=2.5))
        ax.text(row.start_s + row.length_s / 2, 12, f"{row.start_s:.1f} s", ha="center", va="bottom", fontsize=9,
                color=TEXT, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    _frequency_axis(ax)
    ax.set_xlabel("Time in the song (s); dashed lines: the 5 equal sections")
    ax.set_title(f"5 excerpts per song (track {song['track_id']}, {song['genre']}): one random 1 s start in each of "
                 "5 equal sections (orange),\nso they cover the whole song and never overlap", loc="left")

    first = queries[queries["excerpt_id"] == excerpts["excerpt_id"].iloc[0]]
    for column, (row, audio) in enumerate(zip(first.itertuples(), query_audios)):
        ax = fig.add_subplot(grid[1, column])
        spectrogram = log_mel(audio)
        frames, bands = find_peaks(spectrogram)
        ax.imshow(spectrogram, origin="lower", aspect="auto", cmap=SEQUENTIAL,
                  extent=[-0.5, spectrogram.shape[1] - 0.5, -0.5, 255.5])
        ax.scatter(frames, bands, s=14, color=ORANGE, edgecolor="white", linewidth=0.5, zorder=3)
        label = "clean" if np.isnan(row.snr_db) else f"{row.snr_db:g} dB SNR"
        ax.set_title(f"{label}: {len(frames)} peaks", loc="left")
        ax.set_xlabel("Frame")
        if column == 0:
            _frequency_axis(ax)
        else:
            ax.set_yticks([])
    fig.text(0.01, -0.02, f"Bottom: the first excerpt ({first['start_s'].iloc[0]:.2f} s) with the same 1 s piece of "
             f"validation noise ({first['noise_category'].iloc[0]}, ESC-50 fold 4) at every level.\n"
             "Noise scaled so that RMS(music) / RMS(noise) = 10^(SNR/20): at 0 dB they are equally loud. "
             "Orange dots: Shazam peaks.", fontsize=10, color=TEXT_SECONDARY, ha="left", va="top")
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)


def _ordered(summary):
    return summary.set_index("snr").loc[[s for s in SNR_ORDER if s in set(summary["snr"])]]


def identification_results(results, summary, info, name, out_dir, split, stage_names=None, score_kind="matches"):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = _ordered(summary)
    x = np.arange(len(summary))
    labels = {"0 dB": "0 dB\n(noise as loud\nas music)", "5 dB": "5 dB", "10 dB": "10 dB", "clean": "clean"}

    # 1. Recall@1 and position accuracy against noise level.
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for column, low, high, label, color, dx in (
            ("recall_at_1", "recall_low", "recall_high", "Right song ranked first (recall@1)", BLUE, -0.04),
            ("position_accuracy", "position_low", "position_high", "Right song and start within ±0.5 s", ORANGE,
             0.04)):
        y = 100 * summary[column]
        # Clipped at 0: at 100% the Wilson bound can land a rounding error below the rate.
        err = [100 * (summary[column] - summary[low]).clip(lower=0), 100 * (summary[high] - summary[column]).clip(lower=0)]
        ax.errorbar(x + dx, y, yerr=err, color=color, linewidth=2, marker="o", markersize=7, capsize=4, label=label)
        for xi, yi in zip(x + dx, y):
            ax.text(xi + (0.08 if color == BLUE else 0.08), yi - (3.5 if color == ORANGE else -1.5), f"{yi:.1f}",
                    fontsize=8, color=TEXT)
    ax.axhline(100 / info["songs"], color=TEXT_SECONDARY, linewidth=1, linestyle=":")
    ax.text(x[-1], 100 / info["songs"] + 1.5, f"random guess: {100 / info['songs']:.0f}%", ha="right", fontsize=8,
            color=TEXT_SECONDARY)
    ax.set_xticks(x, [labels.get(s, s) for s in summary.index])
    ax.set_xlabel("Signal-to-noise ratio of the query (more noise to the left)")
    ax.set_ylabel("Queries (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    ax.set_title(f"{name} on {split} queries: {int(summary['queries'].iloc[0])} 1 s queries per level, "
                 f"{info['songs']} songs indexed\nError bars: 95% interval", loc="left")
    fig.savefig(out_dir / f"recall_vs_snr_{split}.png")
    plt.close(fig)

    # 2. Scores: right song against best wrong song, per noise level.
    fig, axes = plt.subplots(1, len(summary), figsize=(13, 4), sharey=True, layout="constrained")
    if score_kind == "matches":
        top = int(np.percentile(results["true_score"], 99)) + 2
        bins = np.arange(0, top + 1) - 0.5
    else:  # cosine similarity
        top = 1.0
        bins = np.linspace(min(results["best_wrong_score"].min(), results["true_score"].min()), 1.0, 41)
    for ax, snr in zip(axes, summary.index):
        group = results[results["snr_db"].fillna(np.inf).map(lambda v: "clean" if np.isinf(v) else f"{v:g} dB")
                        == snr]
        ax.hist(group["true_score"].clip(upper=top), bins=bins, color=BLUE, alpha=0.5, label="right song")
        ax.hist(group["best_wrong_score"].clip(upper=top), bins=bins, histtype="step", color=ORANGE, linewidth=1.6,
                label="best wrong song")
        ax.set_title(f"{snr}: wrong answer in {100 * (1 - group['hit'].mean()):.1f}%\n"
                     f"median score of the right song: {group['true_score'].median():{'.0f' if score_kind == 'matches' else '.2f'}}",
                     loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Queries")
    axes[-1].legend(frameon=False, loc="upper right")
    if score_kind == "matches":
        fig.supxlabel("Score = matching hashes at the song's best offset (the answer is the highest-scoring song)",
                      fontsize=10, color=TEXT_SECONDARY)
        fig.suptitle("Why noise causes errors: the right song's score falls towards the level of chance matches "
                     "with other songs (always ≤ ~10)", x=0.01, ha="left", fontsize=11)
    else:
        fig.supxlabel("Score = cosine similarity of the query to the song's closest indexed segment "
                      "(the answer is the highest-scoring song)", fontsize=10, color=TEXT_SECONDARY)
        fig.suptitle(f"{name}: with more noise the right song's similarity falls towards that of the best wrong song",
                     x=0.01, ha="left", fontsize=11)
    fig.savefig(out_dir / f"match_scores_{split}.png")
    plt.close(fig)

    # 3. Which noises and which genres are hardest (all noisy levels together).
    noisy = results[results["snr_db"].notna()].copy()
    noisy["noise_group"] = noisy["noise_category"].map(_esc50_group(results))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, column, title in ((axes[0], "noise_group", "By type of noise (ESC-50 group)"),
                              (axes[1], "genre", "By music genre")):
        rates = noisy.groupby(column)["hit"].agg(["sum", "count"])
        rates["rate"] = rates["sum"] / rates["count"]
        rates = rates.sort_values("rate")
        low, high = zip(*(_wilson(s, c) for s, c in zip(rates["sum"], rates["count"])))
        y = np.arange(len(rates))
        ax.barh(y, 100 * rates["rate"], color=BLUE, height=0.6)
        ax.errorbar(100 * rates["rate"], y, xerr=[100 * (rates["rate"] - np.array(low)),
                                                   100 * (np.array(high) - rates["rate"])],
                    fmt="none", color=TEXT, capsize=3, linewidth=1)
        for yi, (rate, count) in enumerate(zip(rates["rate"], rates["count"])):
            ax.text(1, yi, f"{100 * rate:.0f}%  (n={count})", va="center", fontsize=8, color="white")
        ax.set_yticks(y, rates.index)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Recall@1 (%), noisy queries (10, 5 and 0 dB together)")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")
    fig.suptitle(f"{name}: where it fails (error bars: 95% interval)", x=0.01, ha="left", fontsize=11)
    fig.savefig(out_dir / f"failures_by_group_{split}.png")
    plt.close(fig)

    # 4. Latency and memory.
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    total_ms = 1000 * results["time_total_s"]
    axes[0].hist(total_ms, bins=60, color=BLUE)
    for q, style in ((0.5, "--"), (0.95, ":")):
        axes[0].axvline(total_ms.quantile(q), color=TEXT, linestyle=style, linewidth=1)
        axes[0].text(total_ms.quantile(q), 0.97 if q == 0.5 else 0.89, f" {'median' if q == 0.5 else '95th pct.'} "
                     f"{total_ms.quantile(q):.1f} ms", transform=axes[0].get_xaxis_transform(), va="top", fontsize=8)
    axes[0].set_xlabel("Time per query, audio to ranking (ms)")
    axes[0].set_ylabel("Queries")
    threads = int(info.get("threads", 1))
    axes[0].set_title(f"Latency per query ({'one CPU thread' if threads == 1 else f'{threads} CPU threads'}, "
                      "MP3 decoding not counted)", loc="left")
    stage_names = stage_names or ("Front end (log-mel)", "Peaks and hashes", "Search in the index")
    stages = dict(zip(stage_names, ("time_front_end_s", "time_fingerprint_s", "time_search_s")))
    medians = [1000 * results[c].median() for c in stages.values()]
    axes[1].barh(np.arange(3), medians, color=[BLUE, ORANGE, TEXT_SECONDARY], height=0.55)
    for i, m in enumerate(medians):
        axes[1].text(m, i, f" {m:.2f} ms", va="center", fontsize=9)
    axes[1].set_yticks(np.arange(3), list(stages))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Median time (ms)")
    axes[1].set_xlim(0, max(medians) * 1.35)
    axes[1].set_title(f"By stage. Index: {info['memory_bytes'] / 1e6:.2f} MB for {info['audio_s'] / 60:.0f} min "
                      f"of audio\n({info['memory_bytes'] / 1e6 / (info['audio_s'] / 3600):.1f} MB per hour), "
                      f"built in {info['build_s']:.1f} s", loc="left")
    fig.savefig(out_dir / f"latency_memory_{split}.png")
    plt.close(fig)


def _wilson(hits, n, z=1.96):
    p = hits / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def _esc50_group(results):
    """category name -> ESC-50 group, from the class number at the end of the file name."""
    from segment_selector import SPLITS_DIR

    noise = pd.concat([pd.read_csv(SPLITS_DIR / f"{n}.csv") for n in ("noise_train", "noise_val", "noise_test")])
    target = noise["filename"].str.extract(r"-(\d+)\.wav$")[0].astype(int)
    return dict(zip(noise["category"], [ESC50_GROUPS[t // 10] for t in target]))
