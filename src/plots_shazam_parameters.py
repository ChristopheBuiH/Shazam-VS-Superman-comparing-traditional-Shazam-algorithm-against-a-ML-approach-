"""What each Shazam parameter does, shown on validation songs and queries.

Illustration only: the parameters in shazam.py are not changed. Some panels
try other values temporarily to show the trade-off they control.

    python src/plots_shazam_parameters.py   -> figures/shazam/parameters/

Measures used (on one excerpt per validation song, 100 excerpts):
  - peak survival: share of the peaks of the clean excerpt that are still
    peaks, at exactly the same frame and band, once noise is added;
  - surviving hashes: hashes of the clean excerpt (same value, same anchor
    frame) still produced by the noisy excerpt. Only these can vote for the
    right song at the right offset, so they bound its score.
"""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import shazam
from plots import BLUE, GRID, ORANGE, SEQUENTIAL, TEXT, TEXT_SECONDARY, _frequency_axis, plt
from queries import load_queries, load_query
from segment_selector import DATA_DIR, SAMPLE_RATE, SPLITS_DIR, load_audio

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures" / "shazam" / "parameters"
FAINT = "#b5b3ad"
DARK = "#0d366b"
SNRS = [None, 10.0, 5.0, 0.0]
SNR_LABELS = ["clean", "10 dB", "5 dB", "0 dB"]
RADII = [(2, 4, "small: ±2 frames, ±4 bands"), (5, 8, "current: ±5 frames, ±8 bands"),
         (10, 16, "large: ±10 frames, ±16 bands")]
RADIUS_COLORS = [FAINT, BLUE, DARK]
FAN_OUTS = [2, 5, 10, 20]
MAX_DTS = [(10, FAINT), (20, BLUE), (31, DARK)]


@contextmanager
def settings(**values):
    """Temporarily change parameters of shazam.py (its functions read them at call time)."""
    old = {name: getattr(shazam, name) for name in values}
    for name, value in values.items():
        setattr(shazam, name, value)
    try:
        yield
    finally:
        for name, value in old.items():
            setattr(shazam, name, value)


def excerpts():
    """One excerpt per validation song: its query rows at every SNR level, clean first."""
    queries = load_queries("val")
    first = queries[queries["excerpt_id"] % 5 == 0]
    groups = []
    for _, group in first.groupby("excerpt_id"):
        group = group.assign(order=group["snr_db"].fillna(np.inf)).sort_values("order", ascending=False)
        groups.append([load_query(row) for _, row in group.iterrows()])
    return groups  # [excerpt][snr index] -> audio, SNR order as in SNRS


def survival(groups):
    """Per SNR level: peak survival (all peaks pooled) and surviving hashes per excerpt."""
    peak_rates, hash_counts = [], []
    for level in range(1, len(SNRS)):
        kept = total = 0
        counts = []
        for audios in groups:
            c_hashes, c_anchors, c_frames, c_bands, _ = shazam.fingerprint(audios[0])
            n_hashes, n_anchors, n_frames, n_bands, _ = shazam.fingerprint(audios[level])
            clean_peaks = set(zip(c_frames.tolist(), c_bands.tolist()))
            kept += len(clean_peaks & set(zip(n_frames.tolist(), n_bands.tolist())))
            total += len(clean_peaks)
            counts.append(len(set(zip(c_hashes.tolist(), c_anchors.tolist()))
                              & set(zip(n_hashes.tolist(), n_anchors.tolist()))))
        peak_rates.append(kept / total)
        hash_counts.append(counts)
    return peak_rates, hash_counts


def per_second(songs, what):
    """Peaks or hashes per second of audio over whole songs."""
    n = seconds = 0
    for audio in songs:
        hashes, _, frames, _, _ = shazam.fingerprint(audio)
        n += len(frames) if what == "peaks" else len(hashes)
        seconds += len(audio) / SAMPLE_RATE
    return n / seconds


# ---------- 0. frames and bands ----------

def frames_and_bands_figure(query, out_file):
    """The grid every parameter is counted in: frames (time steps) and mel bands."""
    from features import F_MAX, F_MIN, N_MELS, hz_to_mel, mel_to_hz
    centres = mel_to_hz(np.linspace(hz_to_mel(F_MIN), hz_to_mel(F_MAX), N_MELS + 2))[1:-1]
    _, _, frames, bands, spectrogram = shazam.fingerprint(query)
    n_frames = spectrogram.shape[1]
    fig = plt.figure(figsize=(13, 5.6), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.15])

    ax = fig.add_subplot(grid[0])
    ax.imshow(spectrogram, origin="lower", aspect="auto", cmap=SEQUENTIAL,
              extent=[-0.5, n_frames - 0.5, -0.5, N_MELS - 0.5])
    frame, band = 12, 120
    ax.add_patch(Rectangle((frame - 0.5, -0.5), 1, N_MELS, fill=False, edgecolor=ORANGE, linewidth=2))
    ax.add_patch(Rectangle((-0.5, band - 0.5), n_frames, 1, fill=False, edgecolor=ORANGE, linewidth=2))
    ax.annotate(f"frame {frame}: one column,\n{1000 * shazam.FRAME_S:.0f} ms of time", (frame + 0.5, 225),
                (frame + 3, 225), color=TEXT, fontsize=10, va="center",
                arrowprops=dict(arrowstyle="->", color=TEXT, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.annotate(f"band {band}: one row, a narrow\nrange of pitch around {centres[band]:.0f} Hz",
                (20, band + 0.5), (16, band + 35), color=TEXT, fontsize=10,
                arrowprops=dict(arrowstyle="->", color=TEXT, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("Frame (32 ms each): a 1 s query has 32")
    ax.set_ylabel("Mel band (256, from 300 Hz to 4 kHz)")
    hz = ax.twinx()
    hz.set_ylim(ax.get_ylim())
    _frequency_axis(hz)
    hz.set_ylabel("Frequency (Hz)")
    ax.set_title("A 1 s clean validation query: 32 frames × 256 bands. Each cell is the\n"
                 "loudness (dB) of one band during one frame; darker = louder", loc="left")

    ax = fig.add_subplot(grid[1])
    # Zoom on the peak closest to the middle of the grid.
    middle = np.argmin(np.abs(frames - n_frames / 2) + np.abs(bands - 120) / 8)
    pf, pb = int(frames[middle]), int(bands[middle])
    lo, hi = max(pb - 14, 0), min(pb + 15, N_MELS)
    x = np.arange(n_frames + 1) - 0.5
    y = np.arange(lo, hi + 1) - 0.5
    ax.pcolormesh(x, y, spectrogram[lo:hi], cmap=SEQUENTIAL, edgecolors="white", linewidth=0.3)
    rt, rf = shazam.PEAK_TIME_RADIUS, shazam.PEAK_FREQ_RADIUS
    ax.add_patch(Rectangle((pf - rt - 0.5, pb - rf - 0.5), 2 * rt + 1, 2 * rf + 1, fill=False,
                           edgecolor=TEXT, linewidth=2))
    shown = (bands >= lo) & (bands < hi)
    ax.scatter(frames[shown], bands[shown], s=50, color=ORANGE, edgecolor="white", linewidth=0.8, zorder=3)
    ax.annotate(f"box of ±{rt} frames × ±{rf} bands:\nthe orange cell is the loudest\nof its box, so it is a peak",
                (pf + rt + 0.5, pb + rf), (pf + rt + 2, pb + rf + 3), fontsize=10, color=TEXT,
                arrowprops=dict(arrowstyle="->", color=TEXT, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(-0.5, n_frames - 0.5)
    ax.set_ylim(lo - 0.5, hi - 0.5)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Mel band")
    ax.set_title(f"Zoom on bands {lo}–{hi - 1}: one square = one frame × one band.\n"
                 "Radii and time gaps are counted in frames, zone heights in bands", loc="left")
    fig.savefig(out_file)
    plt.close(fig)


# ---------- 1. peak neighbourhood ----------

def peak_picking_figure(song, groups, out_file):
    fig = plt.figure(figsize=(13, 8.2), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    first, last = int(10 / shazam.FRAME_S), int(12 / shazam.FRAME_S)
    densities, survivals = [], []
    for column, (rt, rf, label) in enumerate(RADII):
        with settings(PEAK_TIME_RADIUS=rt, PEAK_FREQ_RADIUS=rf):
            _, _, frames, bands, spectrogram = shazam.fingerprint(song)
            densities.append(len(frames) / (len(song) / SAMPLE_RATE))
            survivals.append(survival(groups)[0])
        ax = fig.add_subplot(grid[0, column])
        ax.imshow(spectrogram[:, first:last], origin="lower", aspect="auto", cmap=SEQUENTIAL,
                  extent=[first - 0.5, last - 0.5, -0.5, 255.5])
        shown = (frames >= first) & (frames < last)
        ax.scatter(frames[shown], bands[shown], s=16, color=ORANGE, edgecolor="white", linewidth=0.5, zorder=3)
        middle = np.flatnonzero(shown)[np.argmin(np.abs(frames[shown] - (first + last) / 2)
                                                 + np.abs(bands[shown] - 128) / 4)]
        ax.add_patch(Rectangle((frames[middle] - rt - 0.5, bands[middle] - rf - 0.5), 2 * rt + 1, 2 * rf + 1,
                               fill=False, edgecolor=TEXT, linewidth=1.5))
        ax.set_xticks([first, (first + last) // 2, last], ["10 s", "11 s", "12 s"])
        _frequency_axis(ax)
        if column:
            ax.set_ylabel("")
        ax.set_title(f"{label}\n{densities[-1]:.0f} peaks per second", loc="left")
    fig.text(0.01, 1.01, "PEAK_TIME_RADIUS and PEAK_FREQ_RADIUS: a point is a peak if it is the loudest of its "
             "box (black: the box of one peak). Bigger box, fewer peaks", fontsize=12, ha="left")

    ax = fig.add_subplot(grid[1, :2])
    x = np.arange(len(SNRS) - 1)
    for (rt, rf, label), rates, color in zip(RADII, survivals, RADIUS_COLORS):
        ax.plot(x, 100 * np.array(rates), marker="o", color=color, linewidth=2, label=label)
        if color == BLUE:
            for xi, rate in zip(x, rates):
                ax.text(xi, 100 * rate + 3, f"{100 * rate:.0f}%", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(x, SNR_LABELS[1:])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Peaks of the clean excerpt\nstill there with noise (%)")
    ax.set_xlabel("Noise level of the query")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("Peak survival over 100 validation excerpts: the box size barely changes the share of peaks\n"
                 "that noise leaves in place. It changes how many peaks there are (right)", loc="left")

    ax = fig.add_subplot(grid[1, 2])
    ax.barh([label.split(":")[0] for _, _, label in RADII][::-1], densities[::-1], color=RADIUS_COLORS[::-1])
    for i, d in enumerate(densities[::-1]):
        ax.text(d + 1, i, f"{d:.0f}", va="center", fontsize=9)
    ax.set_xlabel("Peaks per second (this song)")
    ax.set_title("Density: more peaks, more hashes,\nbigger index", loc="left")
    fig.savefig(out_file)
    plt.close(fig)
    return densities, survivals


# ---------- 2. peak range ----------

def peak_range_figure(songs, groups, out_file):
    """Level of every local maximum below the loudest point, whole songs vs 1 s queries."""
    def levels(audio):
        spectrogram = shazam.log_mel(audio)
        local = shazam._max_filter(shazam._max_filter(spectrogram, shazam.PEAK_FREQ_RADIUS, 0),
                                   shazam.PEAK_TIME_RADIUS, 1)
        below = spectrogram.max() - spectrogram[spectrogram == local]
        return below[below < 79.9]  # the 80 dB floor of the front end is flat, not a peak

    sets = [("whole songs (what is indexed)", np.concatenate([levels(a) for a in songs]), BLUE),
            ("1 s clean queries", np.concatenate([levels(g[0]) for g in groups]), ORANGE),
            ("1 s queries at 0 dB", np.concatenate([levels(g[3]) for g in groups]), DARK)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True, layout="constrained")
    bins = np.arange(0, 81, 2)
    for ax, (label, values, color) in zip(axes, sets):
        ax.hist(values, bins=bins, color=color, alpha=0.8)
        for cut, style in ((30, ":"), (50, "--")):
            ax.axvline(cut, color=TEXT, linestyle=style, linewidth=1.2)
        share = {cut: np.mean(values <= cut) for cut in (30, 50)}
        ax.set_title(f"{label}\nkept at 50 dB: {share[50]:.0%}   at 30 dB: {share[30]:.0%}", loc="left")
        ax.set_xlabel("dB below the loudest point of the spectrogram")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0].text(50.8, axes[0].get_ylim()[1] * 0.92, "current\n50 dB", fontsize=8)
    axes[0].text(30.8, axes[0].get_ylim()[1] * 0.92, "30 dB", fontsize=8)
    fig.suptitle("PEAK_RANGE_DB: candidate peaks quieter than this (relative to the loudest point) are dropped.\n"
                 "It must stay below 80 dB, the floor of the front end: flat floor areas would all count as peaks",
                 x=0.01, ha="left", fontsize=12)
    fig.savefig(out_file)
    plt.close(fig)
    return {label: float(np.mean(values <= 50)) for label, values, _ in sets}


# ---------- 3. target zone and fan-out ----------

def target_zone_figure(song, songs, groups, out_file):
    fig = plt.figure(figsize=(13, 8.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])

    # a. one anchor: the peaks of its zone, the ones paired and the ones skipped by FAN_OUT
    ax = fig.add_subplot(grid[:, 0])
    _, _, frames, bands, spectrogram = shazam.fingerprint(song)
    counts = [np.sum((frames >= frames[i] + shazam.TARGET_MIN_DT) & (frames <= frames[i] + shazam.TARGET_MAX_DT)
                     & (np.abs(bands - bands[i]) <= shazam.TARGET_MAX_DF)) for i in range(len(frames))]
    anchor = int(np.argmax(np.where(np.array(counts) <= 16, counts, 0)))
    t0, f0 = frames[anchor], bands[anchor]
    zone = np.flatnonzero((frames >= t0 + shazam.TARGET_MIN_DT) & (frames <= t0 + shazam.TARGET_MAX_DT)
                          & (np.abs(bands - f0) <= shazam.TARGET_MAX_DF))
    paired, skipped = zone[: shazam.FAN_OUT], zone[shazam.FAN_OUT :]
    span = (t0 - 6, t0 + 34)
    lo, hi = max(0, f0 - 60), min(255, f0 + 60)
    ax.imshow(spectrogram[lo : hi + 1, span[0] : span[1]], origin="lower", aspect="auto", cmap=SEQUENTIAL,
              alpha=0.55, extent=[span[0] - t0 - 0.5, span[1] - t0 - 0.5, lo - 0.5, hi + 0.5])
    ax.add_patch(Rectangle((shazam.TARGET_MIN_DT - 0.5, f0 - shazam.TARGET_MAX_DF - 0.5),
                           shazam.TARGET_MAX_DT - shazam.TARGET_MIN_DT + 1, 2 * shazam.TARGET_MAX_DF + 1,
                           fill=False, edgecolor=BLUE, linewidth=2))
    ax.axvline(31.5, color=TEXT, linestyle=":", linewidth=1.2)
    ax.text(31.2, hi - 3, "a 1 s query\nis 32 frames", ha="right", va="top", fontsize=8)
    others = (frames >= span[0]) & (frames < span[1]) & (bands >= lo) & (bands <= hi)
    ax.scatter(frames[others] - t0, bands[others], s=14, color=FAINT, zorder=2)
    for j in paired:
        ax.plot([0, frames[j] - t0], [f0, bands[j]], color=BLUE, linewidth=1, zorder=2)
    ax.scatter(frames[paired] - t0, bands[paired], s=30, color=BLUE, zorder=3, label=f"paired: the {len(paired)} "
               f"nearest in time (FAN_OUT = {shazam.FAN_OUT})")
    if len(skipped):
        ax.scatter(frames[skipped] - t0, bands[skipped], s=40, facecolor="white", edgecolor=BLUE, linewidth=1.5,
                   zorder=3, label="in the zone but skipped: FAN_OUT reached")
    ax.scatter([0], [f0], s=80, color=ORANGE, edgecolor=TEXT, zorder=4, label="anchor")
    ax.annotate("", (shazam.TARGET_MAX_DT + 0.5, f0 - shazam.TARGET_MAX_DF - 4),
                (shazam.TARGET_MIN_DT - 0.5, f0 - shazam.TARGET_MAX_DF - 4),
                arrowprops=dict(arrowstyle="<->", color=BLUE))
    ax.text((shazam.TARGET_MIN_DT + shazam.TARGET_MAX_DT) / 2, f0 - shazam.TARGET_MAX_DF - 8,
            f"TARGET_MIN_DT {shazam.TARGET_MIN_DT} to TARGET_MAX_DT {shazam.TARGET_MAX_DT} frames",
            ha="center", va="top", fontsize=8, color=BLUE)
    ax.annotate("", (shazam.TARGET_MAX_DT + 2, f0 + shazam.TARGET_MAX_DF + 0.5), (shazam.TARGET_MAX_DT + 2, f0),
                arrowprops=dict(arrowstyle="<->", color=BLUE))
    ax.text(shazam.TARGET_MAX_DT + 2.6, f0 + shazam.TARGET_MAX_DF / 2, f"TARGET_MAX_DF\n±{shazam.TARGET_MAX_DF} "
            "bands", va="center", fontsize=8, color=BLUE)
    ax.set_xlim(span[0] - t0 - 0.5, span[1] - t0 - 0.5)
    ax.set_ylim(lo - 0.5, hi + 0.5)
    ax.set_xlabel("Frames after the anchor (32 ms each)")
    ax.set_ylabel("Mel band")
    ax.legend(frameon=True, fontsize=8, loc="upper left", facecolor="white", edgecolor=GRID)
    ax.set_title("The target zone (blue box) of one anchor: every pair is one hash", loc="left")

    # b, c. fan-out and zone length against index size and surviving hashes
    density, surviving = {}, {}
    for max_dt, _ in MAX_DTS:
        for fan_out in FAN_OUTS:
            with settings(TARGET_MAX_DT=max_dt, FAN_OUT=fan_out):
                density[max_dt, fan_out] = per_second(songs, "hashes")
                counts = survival(groups)[1]
                surviving[max_dt, fan_out] = [np.median(c) for c in counts]
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 1])
    for max_dt, color in MAX_DTS:
        label = f"TARGET_MAX_DT = {max_dt} frames ({max_dt * shazam.FRAME_S:.2f} s)" + (
            " (current)" if max_dt == shazam.TARGET_MAX_DT else "")
        ax_b.plot(FAN_OUTS, [density[max_dt, f] for f in FAN_OUTS], marker="o", color=color, linewidth=2,
                  label=label)
        ax_c.plot(FAN_OUTS, [surviving[max_dt, f][2] for f in FAN_OUTS], marker="o", color=color, linewidth=2)
    bytes_per_hash = 8  # 4 (hash) + 2 (song) + 2 (time)
    current = density[shazam.TARGET_MAX_DT, shazam.FAN_OUT]
    ax_b.annotate(f"current: {current:.0f} hashes/s\n= {current * 3600 * bytes_per_hash / 1e6:.1f} MB per hour "
                  "of music", (shazam.FAN_OUT, current), (12.5, current * 0.45), fontsize=8,
                  arrowprops=dict(arrowstyle="->", color=TEXT, linewidth=0.8))
    ax_b.set_ylabel("Hashes per second of audio\n(index size)")
    ax_b.set_title("More pairs per anchor: the index grows ... up to a ceiling,\n"
                   "since a zone rarely holds more than 10 peaks", loc="left")
    ax_b.legend(frameon=False, fontsize=8)
    ax_c.set_ylabel("Hashes of the clean excerpt\nstill produced at 0 dB (median)")
    ax_c.set_title("... and more hashes survive the noise (the right song's votes),\nbut every extra query hash "
                   "is also another chance match with wrong songs", loc="left")
    for ax in (ax_b, ax_c):
        ax.set_xticks(FAN_OUTS)
        ax.set_xlabel("FAN_OUT (pairs per anchor, at most)")
        ax.grid(axis="y", color=GRID)
        ax.set_ylim(bottom=0)
    fig.savefig(out_file)
    plt.close(fig)
    return density, surviving


# ---------- 4. offset tolerance ----------

def offset_tolerance_figure(index, groups, rows, out_file):
    tolerances = [0, 1, 2, 3, 5]

    def scores(audio, track_id, tolerance):
        hashes, anchors, _, _, spectrogram = shazam.fingerprint(audio)
        songs, offsets, _, _ = index.matches(hashes, anchors)
        shift = spectrogram.shape[1] + tolerance
        width = index.max_time + shift + tolerance + 1
        counts = np.bincount(songs * width + offsets + shift, minlength=len(index.track_ids) * width)
        counts = counts.reshape(len(index.track_ids), width)
        cumulative = np.pad(np.cumsum(counts, axis=1), ((0, 0), (1, 0)))
        windowed = cumulative[:, 2 * tolerance + 1 :] - cumulative[:, : -(2 * tolerance + 1)]
        best = windowed.max(axis=1)
        right = int(np.flatnonzero(index.track_ids == track_id)[0])
        return best[right], np.delete(best, right).max()

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained",
                                     gridspec_kw={"width_ratios": [1, 1.2]})
    # a. raw votes per offset around the true start, one 5 dB query
    row, audios = rows[0], groups[0]
    hashes, anchors, _, _, _ = shazam.fingerprint(audios[2])
    songs, offsets, _, _ = index.matches(hashes, anchors)
    right = int(np.flatnonzero(index.track_ids == row["track_id"])[0])
    true = row["start_s"] / shazam.FRAME_S
    around = np.arange(int(true) - 6, int(true) + 8)
    votes = [np.sum((songs == right) & (offsets == o)) for o in around]
    ax_a.bar(around, votes, color=BLUE, width=0.8)
    ax_a.axvline(true, color=TEXT, linestyle="--", linewidth=1.2)
    ax_a.text(true + 0.15, max(votes) * 0.95, f"true start: frame {true:.2f}\n(between two frames)", fontsize=8)
    ax_a.set_xlabel("Offset = song frame − query frame")
    ax_a.set_ylabel("Matching hashes (right song)")
    ax_a.set_title("Votes of one 5 dB query: they split over neighbouring offsets\n"
                   "OFFSET_TOLERANCE = 1 adds up offset ±1 before taking the best", loc="left")
    ax_a.grid(axis="y", color=GRID)

    # b. right-song score vs best wrong score, by tolerance, 0 dB queries
    right_scores, wrong_scores = [], []
    for tolerance in tolerances:
        pairs = [scores(audios[3], row["track_id"], tolerance) for row, audios in zip(rows, groups)]
        right_scores.append(np.median([p[0] for p in pairs]))
        wrong_scores.append(np.median([p[1] for p in pairs]))
    ax_b.plot(tolerances, right_scores, marker="o", color=BLUE, linewidth=2, label="right song (median)")
    ax_b.plot(tolerances, wrong_scores, marker="o", color=ORANGE, linewidth=2, label="best wrong song (median)")
    for t, r, w in zip(tolerances, right_scores, wrong_scores):
        ax_b.text(t, r + 0.4, f"{r:g}", ha="center", fontsize=8)
        ax_b.text(t, w - 1.1, f"{w:g}", ha="center", fontsize=8)
    ax_b.set_xticks(tolerances)
    ax_b.set_xlabel("OFFSET_TOLERANCE (frames)")
    ax_b.set_ylabel("Score (hashes at the best offset)")
    ax_b.set_ylim(bottom=0)
    ax_b.grid(axis="y", color=GRID)
    ax_b.legend(frameon=False, fontsize=9)
    ax_b.set_title(f"{len(rows)} validation queries at 0 dB: a wider window collects the split votes\n"
                   "of the right song, but also more chance matches for the wrong songs", loc="left")
    fig.savefig(out_file)
    plt.close(fig)
    return right_scores, wrong_scores


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    queries = load_queries("val")
    rows = [row for _, row in queries[(queries["excerpt_id"] % 5 == 0) & queries["snr_db"].isna()].iterrows()]
    groups = excerpts()
    val = pd.read_csv(SPLITS_DIR / "val.csv")
    audios = [load_audio(DATA_DIR / path) for path in val["path"]]
    song = audios[0]
    some_songs = audios[:20]

    frames_and_bands_figure(groups[0][0], OUT_DIR / "0_frames_and_bands.png")
    densities, survivals = peak_picking_figure(song, groups, OUT_DIR / "1_peak_neighbourhood.png")
    print("peaks per second (example song):", np.round(densities, 1))
    print("peak survival at 10/5/0 dB:", [np.round(s, 3).tolist() for s in survivals])
    kept = peak_range_figure(some_songs, groups, OUT_DIR / "2_peak_range.png")
    print("share of local maxima within 50 dB:", {k: round(v, 3) for k, v in kept.items()})
    density, surviving = target_zone_figure(song, some_songs, groups, OUT_DIR / "3_target_zone_fan_out.png")
    print("hashes per second:", {k: round(v, 1) for k, v in density.items()})
    print("median surviving hashes (10/5/0 dB):", {k: v for k, v in surviving.items()})
    index = shazam.ShazamIndex(val["track_id"].to_numpy(), audios)
    right, wrong = offset_tolerance_figure(index, groups, rows, OUT_DIR / "4_offset_tolerance.png")
    print("0 dB median scores by tolerance 0,1,2,3,5: right", right, "best wrong", wrong)
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
