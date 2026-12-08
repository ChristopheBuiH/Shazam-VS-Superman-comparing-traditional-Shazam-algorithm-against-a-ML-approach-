"""Query sets: noisy excerpts of the indexed songs, saved as recipes.

Each song gets QUERIES_PER_SONG excerpts, one at a random start inside each of
QUERIES_PER_SONG equal sections of the song, so the whole song is covered and
no two excerpts overlap. Each excerpt gets one random piece of noise and is
mixed at every level of SNR_LEVELS_DB (NaN = clean): the same excerpts and the
same noise at every level, so differences between levels come from the noise
level only.

The CSV stores how to rebuild each query (song, start, noise, SNR) and the
right answer; load_query() rebuilds the audio. Validation queries use the
validation songs and noise; evaluation queries (built once, at the end) use the
evaluation songs and the test noise.

    python src/queries.py val       -> queries/val.csv
    python src/queries.py val_hard  -> queries/val_hard.csv: the same excerpts and noise at
                                   HARD_SNR_LEVELS_DB (added 2026-12-06, descriptive only:
                                   nothing is chosen from it)
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from segment_selector import DATA_DIR, SAMPLE_RATE, SILENCE_RMS, SPLITS_DIR, load_audio, mix_at_snr, rms

ROOT = Path(__file__).resolve().parents[1]
QUERIES_DIR = ROOT / "queries"

NOISE_FOR = {"val": "noise_val", "eval": "noise_test"}
QUERIES_PER_SONG = 5
QUERY_SECONDS = 1.0
SNR_LEVELS_DB = [np.nan, 10.0, 5.0, 0.0]  # NaN: clean query
HARD_SNR_LEVELS_DB = [-5.0, -10.0]
SEED = 6314
MAX_ATTEMPTS = 50


@lru_cache(maxsize=16)
def cached_audio(relative_path):
    return load_audio(DATA_DIR / relative_path)


def _random_piece(rng, audio, low, high, length):
    """A random start in [low, high] whose piece is not silent; the loudest of
    MAX_ATTEMPTS tries if every try is silent."""
    starts = rng.integers(low, high + 1, size=MAX_ATTEMPTS)
    levels = [rms(audio[s : s + length]) for s in starts]
    loud = [s for s, level in zip(starts, levels) if level >= SILENCE_RMS]
    return int(loud[0]) if loud else int(starts[int(np.argmax(levels))])


def build_queries(split):
    songs = pd.read_csv(SPLITS_DIR / f"{split}.csv")
    noises = pd.read_csv(SPLITS_DIR / f"{NOISE_FOR[split]}.csv")
    rng = np.random.default_rng([SEED, list(NOISE_FOR).index(split)])
    length = int(QUERY_SECONDS * SAMPLE_RATE)
    rows = []
    for song in songs.itertuples():
        audio = load_audio(DATA_DIR / song.path)
        # Section k spans edges[k]..edges[k+1]; the excerpt must end inside it.
        edges = np.linspace(0, len(audio), QUERIES_PER_SONG + 1).astype(int)
        for k in range(QUERIES_PER_SONG):
            start = _random_piece(rng, audio, edges[k], edges[k + 1] - length, length)
            noise = noises.iloc[rng.integers(len(noises))]
            noise_audio = cached_audio(noise["path"])
            noise_start = _random_piece(rng, noise_audio, 0, len(noise_audio) - length, length)
            excerpt_id = len(rows) // len(SNR_LEVELS_DB)
            for snr_db in SNR_LEVELS_DB:
                rows.append({
                    "query_id": len(rows), "excerpt_id": excerpt_id, "track_id": song.track_id,
                    "genre": song.genre, "path": song.path, "start_s": start / SAMPLE_RATE,
                    "length_s": QUERY_SECONDS, "noise_file": noise["filename"], "noise_path": noise["path"],
                    "noise_category": noise["category"], "noise_start_s": noise_start / SAMPLE_RATE,
                    "snr_db": snr_db,
                })
    return pd.DataFrame(rows)


def build_harder(split):
    """The excerpts of <split>.csv with the same noise piece, mixed at HARD_SNR_LEVELS_DB.
    New query ids (0, 1, ...); excerpt_id is kept, so queries can be matched across files."""
    base = load_queries(split)
    base = base[base["snr_db"].isna()].drop(columns="query_id")  # one row per excerpt
    table = pd.concat([base.assign(snr_db=snr_db) for snr_db in HARD_SNR_LEVELS_DB])
    table = table.sort_values(["excerpt_id", "snr_db"], ascending=[True, False], ignore_index=True)
    table.insert(0, "query_id", np.arange(len(table)))
    return table


def load_query(row):
    """The audio of one query, rebuilt from its recipe."""
    start = round(row["start_s"] * SAMPLE_RATE)
    length = round(row["length_s"] * SAMPLE_RATE)
    excerpt = cached_audio(row["path"])[start : start + length]
    if np.isnan(row["snr_db"]):
        return excerpt
    noise_start = round(row["noise_start_s"] * SAMPLE_RATE)
    noise = cached_audio(row["noise_path"])[noise_start : noise_start + length]
    return mix_at_snr(excerpt, noise, row["snr_db"])


def load_queries(split):
    path = QUERIES_DIR / f"{split}.csv"
    if not path.exists():
        QUERIES_DIR.mkdir(exist_ok=True)
        table = build_harder(split.removesuffix("_hard")) if split.endswith("_hard") else build_queries(split)
        table.to_csv(path, index=False)
    return pd.read_csv(path)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    if split.startswith("eval"):
        raise SystemExit("evaluation queries are built once, after every choice is final: "
                         "call build_queries('eval') deliberately")
    table = load_queries(split)
    print(f"queries/{split}.csv: {len(table)} queries = {table['excerpt_id'].nunique()} excerpts x "
          f"{table['snr_db'].nunique(dropna=False)} SNR levels, {table['track_id'].nunique()} songs")
