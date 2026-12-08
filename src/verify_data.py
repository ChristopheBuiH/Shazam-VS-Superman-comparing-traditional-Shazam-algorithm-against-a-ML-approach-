"""Check the contents of FMA-small and ESC-50 against what the datasets announce.

Every MP3 is decoded once, since a file can exist and still be broken. The
per-track results go to splits/fma_small_check.csv and are used by make_splits.py.
"""
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLITS_DIR = ROOT / "splits"
SILENCE_RMS = 1e-4


def fma_relative_path(track_id):
    name = f"{track_id:06d}"
    return f"fma_small/{name[:3]}/{name}.mp3"


def check_track(track_id):
    result = {"track_id": track_id, "path": fma_relative_path(track_id), "readable": False,
              "sample_rate": 0, "channels": 0, "duration_s": 0.0, "stereo_rms": 0.0, "rms": 0.0, "error": ""}
    try:
        audio, sample_rate = sf.read(DATA_DIR / result["path"], dtype="float32", always_2d=True)
    except Exception as error:
        result["error"] = str(error)[:200]
        return result
    # Measured on the mono mix, as used later: opposite-phase channels cancel out.
    mono = audio.mean(axis=1)
    result.update(readable=True, sample_rate=sample_rate, channels=audio.shape[1],
                  duration_s=len(audio) / sample_rate if sample_rate else 0.0,
                  stereo_rms=float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0,
                  rms=float(np.sqrt(np.mean(mono**2))) if len(audio) else 0.0)
    return result


def verify_fma():
    print("=== FMA-small ===")
    tracks = pd.read_csv(DATA_DIR / "fma_metadata" / "tracks.csv", index_col=0, header=[0, 1], low_memory=False)
    small = tracks[tracks[("set", "subset")] == "small"]
    genres = small[("track", "genre_top")]
    print(f"tracks in metadata: {len(small)} (expected 8000)")
    print(f"tracks per genre:\n{genres.value_counts().to_string()}")
    print(f"tracks without a genre: {genres.isna().sum()}")
    print(f"duplicated track ids: {small.index.duplicated().sum()}")

    mp3_count = sum(1 for _ in (DATA_DIR / "fma_small").rglob("*.mp3"))
    print(f"mp3 files on disk: {mp3_count}")

    with multiprocessing.Pool() as pool:
        results = pool.map(check_track, small.index.tolist(), chunksize=32)
    check = pd.DataFrame(results)
    check.insert(1, "genre", genres.loc[check["track_id"]].to_numpy())
    SPLITS_DIR.mkdir(exist_ok=True)
    check.to_csv(SPLITS_DIR / "fma_small_check.csv", index=False)

    readable = check[check["readable"]]
    print(f"decoded: {len(readable)}, failed: {(~check['readable']).sum()}")
    print(f"duration (s):\n{readable['duration_s'].describe().to_string()}")
    print(f"sample rates: {readable['sample_rate'].value_counts().to_dict()}")
    print(f"channels: {readable['channels'].value_counts().to_dict()}")
    print(f"tracks shorter than 29 s: {(readable['duration_s'] < 29).sum()}")
    print(f"silent tracks: {(readable['rms'] < SILENCE_RMS).sum()}")
    unusable = check[~check["readable"] | (check["duration_s"] < 29) | (check["rms"] < SILENCE_RMS)]
    columns = ["track_id", "genre", "duration_s", "stereo_rms", "rms"]
    print(f"problem tracks:\n{unusable[columns].to_string()}")


def verify_esc50():
    print("\n=== ESC-50 ===")
    esc_dir = DATA_DIR / "ESC-50-master"
    meta = pd.read_csv(esc_dir / "meta" / "esc50.csv")
    print(f"clips: {len(meta)} (expected 2000)")
    per_class = meta["category"].value_counts()
    print(f"classes: {len(per_class)}, clips per class: {sorted(set(per_class))}")
    print(f"clips per fold: {meta['fold'].value_counts().sort_index().to_dict()}")

    folds_per_source = meta.groupby("src_file")["fold"].nunique()
    print(f"source recordings: {len(folds_per_source)}, present in several folds: {(folds_per_source > 1).sum()}")

    formats, silent_fractions = set(), []
    for filename in meta["filename"]:
        audio, sample_rate = sf.read(esc_dir / "audio" / filename, dtype="float32", always_2d=True)
        formats.add((sample_rate, audio.shape[1], len(audio) / sample_rate))
        silent_fractions.append(float(np.mean(np.all(audio == 0, axis=1))))
    print(f"formats (sample rate, channels, seconds): {sorted(formats)}")
    silent_fractions = np.array(silent_fractions)
    print(f"clips with digital silence: {(silent_fractions > 0).sum()}, "
          f"more than half silent: {(silent_fractions > 0.5).sum()}, "
          f"fully silent: {(silent_fractions == 1).sum()}")


if __name__ == "__main__":
    verify_fma()
    verify_esc50()
