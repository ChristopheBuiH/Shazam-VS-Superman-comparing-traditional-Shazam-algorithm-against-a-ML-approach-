"""Random segment selector: generates the clean/noisy training examples on the fly.

Each call picks a song, picks a random position, cuts a 1 second segment and mixes
it with a random piece of noise at a random signal-to-noise ratio.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SPLITS_DIR = ROOT / "splits"

SAMPLE_RATE = 8000
SEGMENT_SAMPLES = SAMPLE_RATE  # 1 second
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
    start_s: float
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

    def _random_segment(self, table):
        """Pick a random row of table and a random non-silent segment of its audio."""
        for _ in range(MAX_ATTEMPTS):
            row = table.iloc[self.rng.integers(len(table))]
            audio = self._load(row["path"])
            start = self.rng.integers(len(audio) - SEGMENT_SAMPLES + 1)
            segment = audio[start : start + SEGMENT_SAMPLES]
            if rms(segment) >= SILENCE_RMS:
                return row, start, segment
        raise RuntimeError(f"no non-silent segment found in {MAX_ATTEMPTS} attempts")

    def sample(self):
        song, start, clean = self._random_segment(self.songs)
        noise_row, noise_start, noise = self._random_segment(self.noises)
        snr_db = float(self.rng.uniform(*self.snr_range_db))
        return Pair(
            clean=clean,
            noisy=mix_at_snr(clean, noise, snr_db),
            track_id=int(song["track_id"]),
            start_s=start / SAMPLE_RATE,
            noise_file=noise_row["filename"],
            noise_start_s=noise_start / SAMPLE_RATE,
            snr_db=snr_db,
        )


if __name__ == "__main__":
    selector = SegmentSelector("train", seed=0)
    for _ in range(5):
        pair = selector.sample()
        print(f"track {pair.track_id:6d} at {pair.start_s:6.2f} s | "
              f"{pair.noise_file} at {pair.noise_start_s:4.2f} s | SNR {pair.snr_db:5.2f} dB | "
              f"shapes {pair.clean.shape} {pair.noisy.shape}")
