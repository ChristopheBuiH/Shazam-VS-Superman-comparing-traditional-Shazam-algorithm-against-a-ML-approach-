"""Audio clips for the 10-minute video, rebuilt from the validation query recipes (queries/val*.csv).

Recomputes no result: it reads the query recipes and results/position_errors.csv, rebuilds the audio
with queries.load_query (the exact mix the systems heard, 8 kHz mono), and writes only into
figures/video/audio/:
  noise_levels.wav   one excerpt, clean -> 0 dB -> -10 dB, separated by short silences
  error_example.wav  a CNN run 1 position error: the noisy query, then the true moment, then the
                     moment the CNN chose (both clean)
Each 1 s piece is brought to the same loudness (RMS) with 15 ms fades, so the -10 dB clip is not
louder than the others: what changes is the balance between music and noise.

    python src/video_audio.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from queries import cached_audio, load_query
from segment_selector import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "video" / "audio"
GAP_S = 0.7
TARGET_RMS = 0.08
FADE_S = 0.015


def _level(x):
    x = np.asarray(x, dtype=np.float64)
    x = x * TARGET_RMS / (np.sqrt(np.mean(x ** 2)) + 1e-9)
    n = int(FADE_S * SAMPLE_RATE)
    ramp = np.linspace(0, 1, n)
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    return x


def _join(pieces):
    gap = np.zeros(int(GAP_S * SAMPLE_RATE))
    out = [gap[: len(gap) // 2]]
    for p in pieces:
        out += [_level(p), gap]
    y = np.concatenate(out)
    peak = np.abs(y).max()
    return y * (0.95 / peak) if peak > 0.95 else y


def _write(name, y):
    OUT.mkdir(parents=True, exist_ok=True)
    sf.write(OUT / name, y.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
    print("wrote", (OUT / name).relative_to(ROOT), f"({len(y) / SAMPLE_RATE:.1f} s)")


def _hits(excerpt_id):
    """Which systems name the right song for this validation excerpt, by level (for the narration)."""
    rows = []
    for name in ["shazam", "shazam_untuned", "cnn_run3"]:
        q = pd.concat([pd.read_csv(ROOT / "results" / f"{name}_val_queries.csv"),
                       pd.read_csv(ROOT / "results" / f"{name}_val_hard_queries.csv")])
        q = q[q["excerpt_id"] == excerpt_id]
        rows.append(q.assign(system=name)[["system", "snr_db", "hit", "position_hit"]])
    table = pd.concat(rows)
    table["snr_db"] = table["snr_db"].fillna(99)
    return table.pivot_table(index="system", columns="snr_db", values="hit", aggfunc="first")


def noise_levels(genres=("Pop", "Rock"), noise=("rain", "engine", "vacuum_cleaner", "washing_machine")):
    """One excerpt with a steady noise, at clean, 0 dB and -10 dB (first match, in file order)."""
    easy = pd.read_csv(ROOT / "queries" / "val.csv")
    hard = pd.read_csv(ROOT / "queries" / "val_hard.csv")
    pick = easy[easy["genre"].isin(genres) & easy["noise_category"].isin(noise) & easy["snr_db"].isna()].iloc[0]
    e = pick["excerpt_id"]
    clean = pick
    zero = easy[(easy["excerpt_id"] == e) & (easy["snr_db"] == 0)].iloc[0]
    minus10 = hard[(hard["excerpt_id"] == e) & (hard["snr_db"] == -10)].iloc[0]
    print(f"noise_levels: excerpt {e}, track {pick['track_id']} ({pick['genre']}), start {pick['start_s']:.2f} s, "
          f"noise {pick['noise_category']} ({pick['noise_file']})")
    print(_hits(e).to_string())
    _write("noise_levels.wav", _join([load_query(clean), load_query(zero), load_query(minus10)]))


def error_example(system="cnn_run1", snr_db=10.0):
    """A position error (> 1 s off) at a mild noise level whose true/chosen similarity is closest to
    that system's median: the query, the true moment, the chosen moment."""
    errors = pd.read_csv(ROOT / "results" / "position_errors.csv")
    errors = errors[(errors["system"] == system) & (errors["error_s"].abs() > 1)]
    median = errors["similarity"].median()
    mild = errors[errors["snr_db"] == snr_db].copy()
    row = mild.iloc[(mild["similarity"] - median).abs().argsort().iloc[0]]
    query = pd.read_csv(ROOT / "queries" / "val.csv").set_index("query_id").loc[int(row["query_id"])]
    assert query["track_id"] == row["track_id"] and query["snr_db"] == snr_db
    song = cached_audio(query["path"])
    true = song[round(row["true_start_s"] * SAMPLE_RATE):][:SAMPLE_RATE]
    chosen = song[round(row["estimated_start_s"] * SAMPLE_RATE):][:SAMPLE_RATE]
    print(f"error_example: {system}, query {int(row['query_id'])}, track {row['track_id']} ({row['genre']}), "
          f"{snr_db:g} dB, noise {query['noise_category']}; true start {row['true_start_s']:.2f} s, chosen "
          f"{row['estimated_start_s']:.2f} s, similarity {row['similarity']:.2f} (median {median:.2f})")
    _write("error_example.wav", _join([load_query(query), true, chosen]))


if __name__ == "__main__":
    noise_levels()
    error_example()
