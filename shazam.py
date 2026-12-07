"""Shazam-style landmark fingerprinting (Wang 2003) on the shared log-mel front end.

1. Peaks ("constellation"): points of the log-mel spectrogram that are the
   maximum of their time-frequency neighbourhood and not too far below the
   loudest point. Peaks survive noise better than the rest of the spectrogram.
2. Hashes: each peak (anchor) is paired with up to FAN_OUT later peaks in a
   target zone. A pair is stored as hash = (anchor band, other band, time gap),
   together with the anchor's time.
3. Index: all hashes of all songs, sorted, with their song and time.
4. Matching: the hashes of a query are looked up. For the right song the
   matches agree on one time offset (song time - query time); for wrong songs
   they are scattered. The score of a song is its largest number of matches
   at one offset (give or take OFFSET_TOLERANCE frames).

This version is modified from Wang's: peaks are picked on the 256-band log-mel
spectrogram shared with the neural system (features.py), not on a linear-
frequency spectrogram.
"""
import time

import numpy as np

from features import HOP, N_MELS, SAMPLE_RATE, log_mel

# ---- parameters ----
# Frozen 2026-12-06 after the validation sweep (tune_shazam.py): only the peak box
# changed, from ±5 frames x ±8 bands (initial values) to ±2 x ±4. The other values are
# the initial ones, which the sweep found best or equal.
# Peak picking
PEAK_TIME_RADIUS = 2  # frames (32 ms each): a peak is the maximum of ±2 frames ...
PEAK_FREQ_RADIUS = 4  # ... and ±4 mel bands around it
PEAK_RANGE_DB = 50.0  # and at most 50 dB below the loudest point of the spectrogram
# Pairing: target zone of each anchor
TARGET_MIN_DT = 1  # frames after the anchor
TARGET_MAX_DT = 20  # frames (0.64 s): a pair must fit inside a 1 s query
TARGET_MAX_DF = 32  # mel bands above or below the anchor
FAN_OUT = 10  # at most this many pairs per anchor, nearest in time first
# Matching
OFFSET_TOLERANCE = 1  # frames: offsets this close count together (a query starts between frames)

DT_BITS = 6
assert TARGET_MAX_DT < 2**DT_BITS and N_MELS <= 256
FRAME_S = HOP / SAMPLE_RATE


def _max_filter(x, radius, axis):
    """Moving maximum over ±radius along one axis (edges padded with -inf)."""
    pad = [(0, 0)] * x.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(x, pad, constant_values=-np.inf)
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=axis).max(axis=-1)


def find_peaks(spectrogram):
    """Peaks of a (bands, frames) log-mel spectrogram, as (frames, bands)
    sorted by time then band."""
    local_max = _max_filter(_max_filter(spectrogram, PEAK_FREQ_RADIUS, 0), PEAK_TIME_RADIUS, 1)
    is_peak = (spectrogram == local_max) & (spectrogram >= spectrogram.max() - PEAK_RANGE_DB)
    bands, frames = np.nonzero(is_peak)
    order = np.lexsort((bands, frames))
    return frames[order], bands[order]


def make_hashes(frames, bands):
    """Pair each anchor with up to FAN_OUT peaks of its target zone.
    Returns (hashes, anchor frames)."""
    hashes, anchors = [], []
    for i in range(len(frames)):
        lo = np.searchsorted(frames, frames[i] + TARGET_MIN_DT, "left")
        hi = np.searchsorted(frames, frames[i] + TARGET_MAX_DT, "right")
        others = np.arange(lo, hi)
        others = others[np.abs(bands[others] - bands[i]) <= TARGET_MAX_DF][:FAN_OUT]
        dt = frames[others] - frames[i]
        hashes.append((bands[i].astype(np.uint32) << (8 + DT_BITS)) | (bands[others].astype(np.uint32) << DT_BITS)
                      | dt.astype(np.uint32))
        anchors.append(np.full(len(others), frames[i]))
    if not hashes:
        return np.zeros(0, np.uint32), np.zeros(0, np.int64)
    return np.concatenate(hashes).astype(np.uint32), np.concatenate(anchors).astype(np.int64)


def fingerprint(audio):
    """Audio -> (hashes, anchor frames, peak frames, peak bands, spectrogram)."""
    spectrogram = log_mel(audio)
    frames, bands = find_peaks(spectrogram)
    hashes, anchors = make_hashes(frames, bands)
    return hashes, anchors, frames, bands, spectrogram


class ShazamIndex:
    name = "Shazam"

    def __init__(self, track_ids, audios):
        """Index whole songs: track_ids[i] has audio audios[i] (8 kHz mono)."""
        self.track_ids = np.asarray(track_ids)
        hashes, songs, times = [], [], []
        self.peaks_per_s, self.hashes_per_s = [], []
        for song, audio in enumerate(audios):
            h, t, frames, _, _ = fingerprint(audio)
            hashes.append(h)
            songs.append(np.full(len(h), song, np.uint16))
            times.append(t.astype(np.uint16))
            seconds = len(audio) / SAMPLE_RATE
            self.peaks_per_s.append(len(frames) / seconds)
            self.hashes_per_s.append(len(h) / seconds)
        order = np.argsort(np.concatenate(hashes), kind="stable")
        self.hashes = np.concatenate(hashes)[order]
        self.songs = np.concatenate(songs)[order]
        self.times = np.concatenate(times)[order]
        self.max_time = int(self.times.max()) + 1

    @property
    def memory_bytes(self):
        """Size of the index: one (hash, song, time) entry per stored pair."""
        return self.hashes.nbytes + self.songs.nbytes + self.times.nbytes

    def matches(self, hashes, anchors):
        """Every (song, offset, query time, song time) where a query hash is found."""
        lo = np.searchsorted(self.hashes, hashes, "left")
        hi = np.searchsorted(self.hashes, hashes, "right")
        counts = hi - lo
        rows = np.repeat(lo - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())
        query_times = np.repeat(anchors, counts)
        song_times = self.times[rows].astype(np.int64)
        return self.songs[rows].astype(np.int64), song_times - query_times, query_times, song_times

    def identify(self, audio):
        """Rank all songs for one query. Returns a dict with the ranking, the
        scores, each song's best offset, and the time of each stage (s)."""
        t0 = time.perf_counter()
        spectrogram = log_mel(audio)
        t1 = time.perf_counter()
        frames, bands = find_peaks(spectrogram)
        hashes, anchors = make_hashes(frames, bands)
        t2 = time.perf_counter()
        songs, offsets, _, _ = self.matches(hashes, anchors)
        # Matches per (song, offset), then summed over ±OFFSET_TOLERANCE frames.
        shift = spectrogram.shape[1] + OFFSET_TOLERANCE
        width = self.max_time + shift + OFFSET_TOLERANCE + 1
        counts = np.bincount(songs * width + offsets + shift, minlength=len(self.track_ids) * width)
        counts = counts.reshape(len(self.track_ids), width)
        cumulative = np.pad(np.cumsum(counts, axis=1), ((0, 0), (1, 0)))
        k = 2 * OFFSET_TOLERANCE + 1
        windowed = cumulative[:, k:] - cumulative[:, :-k]
        scores = windowed.max(axis=1)
        best_offsets = windowed.argmax(axis=1) + OFFSET_TOLERANCE - shift
        ranking = np.argsort(-scores, kind="stable")
        t3 = time.perf_counter()
        return {
            "ranking": self.track_ids[ranking], "scores": scores[ranking],
            "start_s": best_offsets[ranking] * FRAME_S, "n_peaks": len(frames), "n_hashes": len(hashes),
            "n_matches": len(songs), "time_front_end_s": t1 - t0, "time_fingerprint_s": t2 - t1,
            "time_search_s": t3 - t2,
        }


PARAMETERS = {name: value for name, value in globals().items()
              if name.isupper() and name.startswith(("PEAK_", "TARGET_", "FAN_", "OFFSET_"))}
