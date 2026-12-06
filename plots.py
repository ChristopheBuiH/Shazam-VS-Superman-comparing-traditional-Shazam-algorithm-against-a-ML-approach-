"""Figures for the report. Each step of the project writes into its own figures/<step>/ folder."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from features import F_MAX, F_MIN, HOP, N_MELS, SAMPLE_RATE, hz_to_mel, log_mel, mel_to_hz
from segment_selector import load_audio

TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_red", ["#104281", "#3987e5", "#f0efec", "#e34948", "#9b2424"])

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "text.color": TEXT, "axes.labelcolor": TEXT_SECONDARY, "axes.edgecolor": GRID,
    "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def _frequency_axis(ax, axis="y"):
    """Label a mel-band axis in Hz."""
    freqs = [300, 500, 1000, 2000, 4000]
    edges = np.linspace(hz_to_mel(F_MIN), hz_to_mel(F_MAX), N_MELS + 2)
    ticks = np.interp(hz_to_mel(freqs), edges[1:-1], np.arange(N_MELS))
    labels = [f"{f:g}" if f < 1000 else f"{f // 1000}k" for f in freqs]
    if axis == "y":
        ax.set_yticks(ticks, labels)
        ax.set_ylabel("Frequency (Hz, mel scale)")
    else:
        ax.set_xticks(ticks, labels)
        ax.set_xlabel("Frequency (Hz, mel scale)")


def log_mel_example(path, title, out_file, segment_start_s=10.0):
    audio = load_audio(path)
    full = log_mel(audio)
    start = int(segment_start_s * SAMPLE_RATE)
    segment = log_mel(audio[start : start + SAMPLE_RATE])

    fig, (ax_full, ax_seg) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3, 1]})
    seconds = full.shape[1] * HOP / SAMPLE_RATE
    image = ax_full.imshow(full, origin="lower", aspect="auto", cmap=SEQUENTIAL, extent=[0, seconds, 0, N_MELS])
    ax_full.add_patch(Rectangle((segment_start_s, 0), 1, N_MELS, fill=False, edgecolor=ORANGE, linewidth=2))
    ax_full.set_title(f"{title}: whole 30 s clip", loc="left")
    ax_full.set_xlabel("Time (s)")
    _frequency_axis(ax_full)

    ax_seg.imshow(segment, origin="lower", aspect="auto", cmap=SEQUENTIAL, extent=[0, 1, 0, N_MELS],
                  vmin=segment.max() - 80, vmax=segment.max())
    ax_seg.set_title(f"1 s input segment ({segment.shape[0]}×{segment.shape[1]})", loc="left")
    ax_seg.set_xlabel(f"Time from {segment_start_s:g} s")
    _frequency_axis(ax_seg)
    for spine in ax_seg.spines.values():
        spine.set_edgecolor(ORANGE)
        spine.set_linewidth(2)
        spine.set_visible(True)

    fig.colorbar(image, ax=[ax_full, ax_seg], label="Log power (dB)", pad=0.01)
    fig.savefig(out_file)
    plt.close(fig)


def _similarity_panel(ax, title, similarity, score, shift_s, start, diagonal, run):
    image = ax.imshow(similarity, origin="lower", cmap=DIVERGING, vmin=-1, vmax=1,
                      extent=[-0.5, similarity.shape[1] - 0.5, -0.5, similarity.shape[0] - 0.5])
    # Outline the best run: `run` cells along the matching diagonal.
    ax.plot([start + diagonal - 0.5, start + diagonal + run - 0.5], [start - 0.5, start + run - 0.5],
            color=TEXT, linewidth=2, solid_capstyle="round")
    ax.set_title(f"{title}\nbest {run} s run: {score:.2f}, B shifted by {shift_s:+.2f} s", loc="left")
    ax.set_xlabel("Second of song B")
    ax.set_ylabel("Second of song A")
    return image


def similarity_matrices(pairs, out_file, run):
    """pairs: list of (title, similarity, score, shift_s, start, diagonal)."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 4.6), squeeze=False)
    for ax, panel in zip(axes[0], pairs):
        image = _similarity_panel(ax, *panel, run)
    fig.colorbar(image, ax=axes[0].tolist(), label="Cosine similarity of the two seconds", pad=0.02)
    fig.savefig(out_file)
    plt.close(fig)


def score_distribution(pair_scores, control_scores, threshold, out_file):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(min(pair_scores.min(), control_scores.min()), 1.0, 81)
    ax.hist(pair_scores, bins=bins, color=BLUE, label=f"All song pairs ({len(pair_scores):,})")
    # Outline only, so song pairs in the same bins stay visible underneath.
    ax.hist(control_scores, bins=bins, histtype="step", color=ORANGE, linewidth=1.8,
            label=f"Known duplicates, controls ({len(control_scores)})")
    ax.axvline(threshold, color=TEXT, linewidth=1.5, linestyle="--")
    above = int((pair_scores >= threshold).sum())
    ax.text(threshold, 1.0, f" threshold {threshold:g}: {above} song pair{'s' * (above != 1)} above",
            color=TEXT, va="bottom", ha="left", transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_xlabel("Audio score: best mean similarity over a run of consecutive seconds")
    ax.set_ylabel("Number of pairs (log)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.savefig(out_file)
    plt.close(fig)


def duplicate_check_figures(songs, features, scores, pair_scores, controls, flagged, threshold, figures_dir,
                            pairs_dir=None):
    from duplicate_check import DATA_DIR, OUT_DIR, RUN_SECONDS, pair_similarity, song_features
    from verify_data import fma_relative_path

    figures_dir.mkdir(parents=True, exist_ok=True)
    index = {track_id: i for i, track_id in enumerate(songs["track_id"])}

    example = songs[songs["split"] == "train"].iloc[0]
    log_mel_example(DATA_DIR / example["path"], f"Track {example['track_id']} ({example['genre']})",
                    figures_dir / "log_mel_example.png")

    def track_features(track_id):
        # Tracks swapped out of the sample by make_splits.py keep their flagged
        # row, but are not in the feature cache.
        if track_id in index:
            return features[index[track_id]]
        return song_features(fma_relative_path(int(track_id)))

    def panel(a, b, label):
        return (f"{label}: {a} vs {b}", *pair_similarity(track_features(a), track_features(b)))

    if len(flagged):
        top = flagged.loc[flagged["audio_score"].idxmax()]
        top_panel = panel(top["track_a"], top["track_b"], "Flagged pair")
    else:
        i, j = np.unravel_index(np.argmax(np.triu(scores, k=1)), scores.shape)
        top_panel = panel(songs["track_id"][i], songs["track_id"][j], "Highest-scoring pair")
    upper = np.triu_indices(len(songs), k=1)
    median_at = np.argsort(pair_scores)[len(pair_scores) // 2]
    typical = [songs["track_id"][k[median_at]] for k in upper]
    similarity_matrices([top_panel, panel(*typical, "Typical pair")],
                        figures_dir / "similarity_flagged_vs_typical.png", RUN_SECONDS)

    score_distribution(pair_scores, controls["score"].to_numpy(), threshold, figures_dir / "score_distribution.png")

    # One matrix per flagged pair, next to its audio, to help when listening.
    for number, row in enumerate(flagged.itertuples(), 1):
        folder = OUT_DIR / "flagged_pairs" / f"pair_{number:02d}_{row.track_a}_{row.track_b}"
        similarity_matrices([panel(row.track_a, row.track_b, f"Pair {number}")], folder / "similarity.png",
                            RUN_SECONDS)


def _outline(ax, x, width, y0, height):
    ax.add_patch(Rectangle((x, y0), width, height, fill=False, edgecolor=ORANGE, linewidth=2))


def front_end_steps(path, title, out_file, segment_start_s=10.0, frame=12):
    """The object at every step of features.log_mel, for one real 1 s segment.

    Each row is one step. Where a step works frame by frame, the left panel
    follows one frame (orange) and the right panel shows the whole object.
    """
    from features import DYNAMIC_RANGE_DB, MEL_FILTERS, N_FFT, POWER_FLOOR, WINDOW, power_spectrogram

    audio = load_audio(path)
    start = int(segment_start_s * SAMPLE_RATE)
    segment = audio[start : start + SAMPLE_RATE].astype(np.float64)
    pad = N_FFT // 2
    padded = np.pad(segment, pad)
    n_frames = 1 + (len(padded) - N_FFT) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP][:n_frames]
    windowed = frames * WINDOW
    power = power_spectrogram(segment)  # (513, 32)
    mel_power = MEL_FILTERS @ power  # (256, 32)
    raw_db = 10 * np.log10(np.maximum(mel_power, POWER_FLOOR))
    floor = raw_db.max() - DYNAMIC_RANGE_DB
    output = log_mel(segment)  # (256, 32)
    assert np.allclose(output, np.maximum(raw_db, floor), atol=1e-3)
    n_bins = power.shape[0]
    freqs = np.linspace(0, SAMPLE_RATE / 2, n_bins)
    ms = 1000 / SAMPLE_RATE  # one sample in ms
    frame_start = (frame * HOP - pad) * ms  # in ms from the segment start
    frame_ms = N_FFT * ms
    faint = "#b5b3ad"

    fig = plt.figure(figsize=(12, 24), layout="constrained")
    # Step 5 uses two rows on the left (overview and zoom) next to one tall panel.
    grid = fig.add_gridspec(7, 2, width_ratios=[1.25, 1], height_ratios=[1, 1.5, 1.1, 1.2, 0.6, 0.7, 1.2])

    # 1. The audio
    ax = fig.add_subplot(grid[0, :])
    t = (np.arange(len(padded)) - pad) * ms
    ax.plot(t, padded, color=BLUE, linewidth=0.6)
    for x0, x1, x_text in ((t[0], 0, t[0] + 3), (1000, t[-1], 1003)):
        ax.axvspan(x0, x1, color=GRID, zorder=0)
        ax.text(x_text, 0.97, "zero\npadding", transform=ax.get_xaxis_transform(), va="top",
                fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlim(t[0], t[-1])
    ax.set_title(f"1. Audio: 1 s of {title} at 8 kHz = a vector of {len(segment)} numbers, shape ({len(segment)},)\n"
                 f"{pad} zeros are added on each side so the first and last frames are centred on the ends",
                 loc="left")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")

    # 2. Overlapping frames
    ax = fig.add_subplot(grid[1, :])
    for k in range(n_frames):
        x0 = (k * HOP - pad) * ms
        color = ORANGE if k == frame else BLUE if k == frame + 1 else faint
        ax.plot([x0, x0 + frame_ms], [k, k], color=color, linewidth=3.5 if k in (frame, frame + 1) else 2,
                solid_capstyle="butt")
    ax.axvspan(t[0], 0, color=GRID, zorder=0)
    ax.axvspan(1000, t[-1], color=GRID, zorder=0)
    # Dimension lines placed where the staircase leaves room: above-right for
    # the frame length, below-left for the hop.
    arrow = dict(arrowstyle="<->", color=TEXT, linewidth=1, shrinkA=0, shrinkB=0)
    guide = dict(color=TEXT, linewidth=0.8, linestyle=":")
    y = frame - 4.5
    for x in (frame_start, frame_start + frame_ms):
        ax.plot([x, x], [frame, y], **guide)
    ax.annotate("", (frame_start, y), (frame_start + frame_ms, y), arrowprops=arrow)
    ax.text(frame_start + frame_ms + 10, y, f"one frame = {N_FFT} samples = {frame_ms:.0f} ms",
            va="center", fontsize=9)
    y = frame + 2.4
    ax.plot([frame_start, frame_start], [frame, y], **guide)
    ax.plot([frame_start + HOP * ms] * 2, [frame + 1, y], **guide)
    ax.annotate("", (frame_start, y), (frame_start + HOP * ms, y), arrowprops=arrow)
    ax.text(frame_start - 10, y, f"hop = {HOP} samples = {HOP * ms:.0f} ms:\nframe {frame + 1} (blue) starts "
            f"this much later,\nso consecutive frames share 75% of their audio", ha="right", va="top", fontsize=9)
    ax.set_ylim(n_frames, -1)
    ax.set_xlim(t[0], t[-1])
    ax.set_yticks([0, 8, 16, 24, n_frames - 1])
    ax.set_ylabel("Frame number")
    ax.set_xlabel("Time (ms), same axis as above")
    ax.set_title(f"2. Cut into {n_frames} overlapping frames: a table of shape ({n_frames} frames, {N_FFT} samples)\n"
                 f"Each bar is the stretch of audio one frame copies; frame {frame} (orange) is followed through "
                 f"the next steps", loc="left")

    # 3. Hamming window
    ax = fig.add_subplot(grid[2, 0])
    n = np.arange(N_FFT)
    peak = np.abs(frames[frame]).max()
    ax.plot(n, frames[frame], color=faint, linewidth=0.6, label="frame as cut")
    ax.plot(n, windowed[frame], color=ORANGE, linewidth=0.8, label="after the window")
    ax.plot(n, peak * WINDOW, color=TEXT, linewidth=1, linestyle="--", label="Hamming window (scaled)")
    ax.set_xlim(0, N_FFT)
    ax.set_xlabel("Sample within the frame")
    ax.set_ylabel("Amplitude")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8)
    ax.set_title(f"3. Multiply each frame by a Hamming window\nFrame {frame}: its edges now fade towards 0",
                 loc="left")
    ax = fig.add_subplot(grid[2, 1])
    limit = np.abs(windowed).max()
    image = ax.imshow(windowed, aspect="auto", cmap=DIVERGING, vmin=-limit, vmax=limit, interpolation="nearest",
                      extent=[0, N_FFT, n_frames - 0.5, -0.5])
    _outline(ax, 0, N_FFT, frame - 0.5, 1)
    fig.colorbar(image, ax=ax, label="Amplitude")
    ax.set_xlabel("Sample within the frame")
    ax.set_ylabel("Frame number")
    ax.set_title(f"Whole object: still ({n_frames}, {N_FFT}),\none row per frame", loc="left")

    # 4. FFT
    ax = fig.add_subplot(grid[3, 0])
    ax.plot(freqs, power[:, frame], color=ORANGE, linewidth=1)
    ax.axvspan(0, F_MIN, color=GRID, zorder=0)
    ax.text(F_MIN / 2, 0.97, "unused\n(< 300 Hz)", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlim(0, SAMPLE_RATE / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (linear)")
    ax.set_title(f"4. FFT of each frame, squared: {N_FFT} samples → {n_bins} frequencies\n"
                 f"Frame {frame}: power every {SAMPLE_RATE / N_FFT:.1f} Hz from 0 to 4000 Hz", loc="left")
    ax = fig.add_subplot(grid[3, 1])
    image = ax.imshow(power, origin="lower", aspect="auto", cmap=SEQUENTIAL, interpolation="nearest",
                      extent=[-0.5, n_frames - 0.5, 0, SAMPLE_RATE / 2])
    _outline(ax, frame - 0.5, 1, 0, SAMPLE_RATE / 2)
    fig.colorbar(image, ax=ax, label="Power (linear)")
    ax.set_xlabel("Frame number")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"Whole object: ({n_bins} frequencies, {n_frames} frames),\nturned so each frame is a column",
                 loc="left")

    # 5. Mel filterbank
    overview, zoom = fig.add_subplot(grid[4, 0]), fig.add_subplot(grid[5, 0])
    shown = 100
    peak_one = MEL_FILTERS / MEL_FILTERS.max(axis=1, keepdims=True)  # for display only
    for m in range(0, N_MELS, 12):
        overview.plot(freqs, peak_one[m], color=faint, linewidth=0.8)
    overview.plot(freqs, peak_one[shown], color=ORANGE, linewidth=1.5)
    overview.set_xlim(0, SAMPLE_RATE / 2)
    overview.set_ylim(0, 1.1)
    overview.set_xlabel("Frequency (Hz)")
    overview.set_title(f"5. Group the {n_bins} frequencies into {N_MELS} mel bands, {F_MIN:g}–{F_MAX:g} Hz\n"
                       f"Top: every 12th triangular filter; they get wider towards high frequencies.\n"
                       f"Bottom: zoom on band {shown} (orange) and its neighbours; dots = FFT frequencies",
                       loc="left")
    lo, hi = np.searchsorted(freqs, 1000), np.searchsorted(freqs, 1250)
    for m in range(shown - 6, shown + 7):
        zoom.plot(freqs[lo:hi], peak_one[m, lo:hi], color=ORANGE if m == shown else faint,
                  linewidth=1.5 if m == shown else 0.8)
    zoom.fill_between(freqs[lo:hi], peak_one[shown, lo:hi], color=ORANGE, alpha=0.3, linewidth=0)
    zoom.plot(freqs[lo:hi], np.zeros(hi - lo), "o", color=TEXT_SECONDARY, markersize=3, clip_on=False)
    zoom.set_xlim(freqs[lo], freqs[hi - 1])
    zoom.set_ylim(0, 1.6)
    zoom.set_yticks([0, 0.5, 1])
    zoom.set_xlabel("Frequency (Hz), zoomed on 1000–1250 Hz")
    overview.set_ylabel("Weight")
    zoom.set_ylabel("Weight")
    zoom.text(0.01, 0.97, f"band {shown} = weighted sum of the power at the dots under its triangle; "
              f"neighbouring triangles overlap", transform=zoom.transAxes, va="top", fontsize=8)
    ax = fig.add_subplot(grid[4:6, 1])
    image = ax.imshow(mel_power, origin="lower", aspect="auto", cmap=SEQUENTIAL, interpolation="nearest",
                      extent=[-0.5, n_frames - 0.5, -0.5, N_MELS - 0.5])
    _outline(ax, frame - 0.5, 1, -0.5, N_MELS)
    fig.colorbar(image, ax=ax, label="Power (linear)")
    _frequency_axis(ax)
    ax.set_xlabel("Frame number")
    ax.set_title(f"Whole object: ({N_MELS} bands, {n_frames} frames)\nIn linear power, a few loud bands hide "
                 f"the rest", loc="left")

    # 6. Decibels and clipping
    ax = fig.add_subplot(grid[6, 0])
    bands = np.arange(N_MELS)
    bottom = min(raw_db[:, frame].min(), floor) - 5
    ax.axhspan(bottom, floor, color=GRID, zorder=0)
    ax.text(2, floor - 1, "clipped zone: values here are raised to the floor", va="top", fontsize=8,
            color=TEXT_SECONDARY)
    ax.plot(bands, output[:, frame], color=ORANGE, linewidth=1.2)
    ax.axhline(floor, color=TEXT, linewidth=1, linestyle="--")
    ax.text(N_MELS - 2, floor + 1, f"floor = loudest value of the segment − {DYNAMIC_RANGE_DB:g} dB",
            ha="right", va="bottom", fontsize=8)
    ax.set_xlim(0, N_MELS - 1)
    ax.set_ylim(bottom, raw_db.max() + 5)
    _frequency_axis(ax, axis="x")
    ax.set_ylabel("Power (dB)")
    clipped_frame = int((raw_db[:, frame] < floor).sum())
    clipped_all = int((raw_db < floor).sum())
    ax.set_title(f"6. Convert to decibels (10·log10), then clip\nvalues more than {DYNAMIC_RANGE_DB:g} dB below "
                 f"the loudest one. Frame {frame}: {clipped_frame} band(s)\nclipped; "
                 f"{clipped_all} of {raw_db.size} values in the whole segment", loc="left")
    ax = fig.add_subplot(grid[6, 1])
    image = ax.imshow(output, origin="lower", aspect="auto", cmap=SEQUENTIAL, interpolation="nearest",
                      extent=[-0.5, n_frames - 0.5, -0.5, N_MELS - 0.5])
    _outline(ax, frame - 0.5, 1, -0.5, N_MELS)
    fig.colorbar(image, ax=ax, label="Power (dB)")
    _frequency_axis(ax)
    ax.set_xlabel("Frame number")
    ax.set_title(f"Output of log_mel: ({N_MELS} bands, {n_frames} frames),\nthe input of both systems", loc="left")

    fig.savefig(out_file)
    plt.close(fig)


def margin_points(p, n):
    """Half-width of the 95% interval of a hit rate measured on n independent
    queries, in percentage points."""
    return 100 * 1.96 * np.sqrt(p * (1 - p) / n)


def query_count_figures(out_dir, songs=200, seed=6314):
    """Why the test set uses 5 queries per song: three figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    per_song = np.arange(1, 26)
    shades = {0.5: "#0d366b", 0.8: "#3987e5", 0.95: "#86b6ef"}

    # 1. Margin against the number of queries.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for p, color in shades.items():
        margins = margin_points(p, songs * per_song)
        ax.plot(per_song, margins, color=color, linewidth=2)
        ax.text(per_song[-1] + 0.3, margins[-1], f"true hit rate {p:.0%}", color=TEXT, va="center", fontsize=9)
    for k, y in ((5, 7.3), (10, 5.9)):
        ax.axvline(k, color=GRID, linewidth=1.2, zorder=0)
        ax.text(k + 0.2, y, f"{k} per song = {songs * k:,} queries\n±{margin_points(0.5, songs * k):.1f} to "
                f"±{margin_points(0.8, songs * k):.1f} points", fontsize=8, color=TEXT_SECONDARY, va="top")
    ax.set_xlim(1, 25)
    ax.set_ylim(0, 7.5)
    ax.set_xticks([1, 5, 10, 15, 20, 25], [f"{k}\n({songs * k:,})" for k in (1, 5, 10, 15, 20, 25)])
    ax.set_xlabel(f"Queries per song (total queries per noise level, {songs} songs)")
    ax.set_ylabel("95% margin (± percentage points)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("How precisely a hit rate is measured, by number of queries\n"
                 "Halving the margin takes four times as many queries", loc="left")
    fig.savefig(out_dir / "margin_vs_queries.png")
    plt.close(fig)

    # 2. Simulated test runs: two systems 5 points apart, measured with few or many queries.
    runs = 20000
    systems = {"System A (true hit rate 80%)": (0.80, BLUE), "System B (true hit rate 85%)": (0.85, ORANGE)}
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for ax, k in zip(axes, (1, 5, 25)):
        n = songs * k
        bins = np.arange(70, 95.01, 0.5)
        for label, (p, color) in systems.items():
            measured = 100 * rng.binomial(n, p, size=runs) / n
            ax.hist(measured, bins=bins, color=color, alpha=0.35, linewidth=0)
            ax.hist(measured, bins=bins, histtype="step", color=color, linewidth=1.5, label=label)
            low, high = np.percentile(measured, [2.5, 97.5])
            y = ax.get_ylim()[1] * (0.92 if p < 0.82 else 0.8)
            ax.annotate("", (low, y), (high, y), arrowprops=dict(arrowstyle="<->", color=color, linewidth=1.2,
                                                                 shrinkA=0, shrinkB=0))
        a, b = (100 * rng.binomial(n, p, size=runs) / n for p, _ in systems.values())
        ax.set_title(f"{k} quer{'y' if k == 1 else 'ies'} per song ({n:,} queries): "
                     f"margin ±{margin_points(0.8, n):.1f} points; the measured gap is reversed or zero "
                     f"in {np.mean(b <= a):.1%} of runs", loc="left", fontsize=10)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlabel("Measured hit rate (%) in one simulated test run")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=2, fontsize=9)
    fig.suptitle(f"{runs:,} simulated test runs per system: where one run's result can land.\n"
                 "Arrows: the middle 95% of runs (the margin on each side of the true value)",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(out_dir / "simulated_runs_two_systems.png")
    plt.close(fig)

    # 3. Songs differ in difficulty: queries from one song succeed or fail together.
    # Illustrative assumption: per-song hit rates spread around 80% (Beta 4 : 1),
    # some songs near 100%, a few hard ones near 50% or below.
    alpha, beta = 4.0, 1.0
    margins_independent = margin_points(0.8, songs * per_song)
    margins_songs = []
    for k in per_song:
        song_rates = rng.beta(alpha, beta, size=(4000, songs))
        measured = rng.binomial(k, song_rates).sum(axis=1) / (songs * k)
        margins_songs.append(100 * 1.96 * measured.std())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(per_song, margins_independent, color=BLUE, linewidth=2)
    ax.text(25.3, margins_independent[-1], "formula: every query\nindependent", fontsize=9, va="center")
    ax.plot(per_song, margins_songs, color=ORANGE, linewidth=2)
    ax.text(25.3, margins_songs[-1], "songs differ in\ndifficulty (simulated)", fontsize=9, va="center")
    floor = 100 * 1.96 * np.sqrt(alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1)) / songs)
    ax.axhline(floor, color=TEXT, linewidth=1, linestyle="--")
    ax.text(1.2, floor + 0.15, f"floor set by having only {songs} songs: ±{floor:.1f} points", fontsize=8)
    ax.axvline(5, color=GRID, linewidth=1.2, zorder=0)
    ax.set_xlim(1, 25)
    ax.set_ylim(0, 6.5)
    ax.set_xlabel("Queries per song")
    ax.set_ylabel("95% margin (± percentage points)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Why many queries per song stop helping\nTrue hit rate 80%; past ~5 per song the margin "
                 "barely moves, because the songs themselves are the limit", loc="left")
    fig.savefig(out_dir / "same_song_effect.png")
    plt.close(fig)


if __name__ == "__main__":
    import pandas as pd

    from segment_selector import DATA_DIR, ROOT

    example = pd.read_csv(ROOT / "splits" / "train.csv").iloc[0]
    out_dir = ROOT / "figures" / "front_end"
    out_dir.mkdir(parents=True, exist_ok=True)
    front_end_steps(DATA_DIR / example["path"], f"track {example['track_id']} ({example['genre']})",
                    out_dir / "front_end_steps.png")
    print(f"wrote {out_dir / 'front_end_steps.png'}")
    query_count_figures(ROOT / "figures" / "test_queries")
    print(f"wrote {ROOT / 'figures' / 'test_queries'}")
