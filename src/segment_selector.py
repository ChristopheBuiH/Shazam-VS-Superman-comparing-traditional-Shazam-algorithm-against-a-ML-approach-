"""Random segment selector: generates the clean/noisy training examples on the fly.

Each call picks a song and a random 1.2 s window of it, then cuts two 1 second
segments at independent random starts inside that window, as in Chang et al.
(2021, section 3.2): the two are offset by up to +/-200 ms, so the model learns
to match a query that is not aligned with the indexed segments. The second
segment is mixed with a random piece of noise at a random signal-to-noise ratio.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLITS_DIR = ROOT / "splits"

SAMPLE_RATE = 8000
SEGMENT_SAMPLES = SAMPLE_RATE  # 1 second
WINDOW_SAMPLES = int(1.2 * SAMPLE_RATE)  # both segments of a pair start inside this window
DEFAULT_SNR_RANGE_DB = (0.0, 10.0)
# Only used to avoid silent pieces: the SNR of a silent segment is undefined and
# many ESC-50 clips are padded with digital silence.
SILENCE_RMS = 1e-4
MAX_ATTEMPTS = 50

# The clean/noisy pairing is only for learning and tuning. The evaluation songs
# and the test noise are deliberately not reachable from here.
NOISE_LIST = {"train": "noise_train", "val": "noise_val"}


@dataclass
class Pair:
    clean: np.ndarray
    noisy: np.ndarray
    track_id: int
    start_s: float  # of the clean segment
    noisy_start_s: float  # of the segment under the noise, within 200 ms of start_s
    noise_file: str
    noise_start_s: float
    snr_db: float


def load_audio(path):
    """Read an audio file as mono at 8 kHz."""
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return soxr.resample(audio.mean(axis=1), sample_rate, SAMPLE_RATE)


def rms(signal):
    return float(np.sqrt(np.mean(signal**2)))


def mix_at_snr(clean, noise, snr_db):
    """Scale the noise so that clean + noise has the requested SNR."""
    return clean + noise * rms(clean) / (rms(noise) * 10 ** (snr_db / 20))


class SegmentSelector:
    """Decoded files stay in memory, about 1 GB for the training split."""

    def __init__(self, split="train", snr_range_db=DEFAULT_SNR_RANGE_DB, seed=None):
        self.songs = pd.read_csv(SPLITS_DIR / f"{split}.csv")
        self.noises = pd.read_csv(SPLITS_DIR / f"{NOISE_LIST[split]}.csv")
        self.snr_range_db = snr_range_db
        self.rng = np.random.default_rng(seed)
        self._cache = {}

    def _load(self, relative_path):
        if relative_path not in self._cache:
            self._cache[relative_path] = load_audio(DATA_DIR / relative_path)
        return self._cache[relative_path]

    def _random_segments(self, table, starts_within, row_index=None):
        """Pick a random row of table (or row `row_index`), a random window of
        its audio, and one segment per draw of a start inside the first
        `starts_within` samples of that window. Retries until no segment is
        silent.

        Returns (row, absolute starts, segments).
        """
        window = starts_within + SEGMENT_SAMPLES
        for _ in range(MAX_ATTEMPTS):
            row = table.iloc[self.rng.integers(len(table)) if row_index is None else row_index]
            audio = self._load(row["path"])
            window_start = self.rng.integers(len(audio) - window + 1)
            starts = window_start + self.rng.integers(starts_within + 1, size=2)
            segments = [audio[s : s + SEGMENT_SAMPLES] for s in starts]
            if all(rms(segment) >= SILENCE_RMS for segment in segments):
                return row, starts, segments
        raise RuntimeError(f"no non-silent segment found in {MAX_ATTEMPTS} attempts")

    def preload(self):
        """Decode every song and noise clip of the split now rather than on first use."""
        for path in [*self.songs["path"], *self.noises["path"]]:
            self._load(path)

    def sample(self, song_index=None):
        """One clean/noisy pair, from a random song or from row `song_index` of the split."""
        song, (start, noisy_start), (clean, shifted) = self._random_segments(
            self.songs, WINDOW_SAMPLES - SEGMENT_SAMPLES, song_index)
        noise_row, (noise_start, _), (noise, _) = self._random_segments(self.noises, 0)
        snr_db = float(self.rng.uniform(*self.snr_range_db))
        return Pair(
            clean=clean,
            noisy=mix_at_snr(shifted, noise, snr_db),
            track_id=int(song["track_id"]),
            start_s=start / SAMPLE_RATE,
            noisy_start_s=noisy_start / SAMPLE_RATE,
            noise_file=noise_row["filename"],
            noise_start_s=noise_start / SAMPLE_RATE,
            snr_db=snr_db,
        )


if __name__ == "__main__":
    selector = SegmentSelector("train", seed=0)
    for _ in range(5):
        pair = selector.sample()
        print(f"track {pair.track_id:6d} at {pair.start_s:6.2f} s, noisy copy offset "
              f"{1000 * (pair.noisy_start_s - pair.start_s):+4.0f} ms | "
              f"{pair.noise_file} at {pair.noise_start_s:4.2f} s | SNR {pair.snr_db:5.2f} dB | "
              f"shapes {pair.clean.shape} {pair.noisy.shape}")
