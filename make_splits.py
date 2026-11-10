"""Build the song split (700/100/200, 125 tracks per genre) and the noise split.

Run verify_data.py first. Writes the lists to splits/:
    train.csv, val.csv, eval.csv
    noise_train.csv (folds 1-3), noise_val.csv (fold 4), noise_test.csv (fold 5)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ESC_DIR = ROOT / "data" / "ESC-50-master"
SPLITS_DIR = ROOT / "splits"

SEED = 6314
TRACKS_PER_GENRE = 125
EVAL_PER_GENRE = 25
VAL_SONGS = 100
MIN_DURATION_S = 29.0
SILENCE_RMS = 1e-4
NOISE_FOLDS = {"noise_train": [1, 2, 3], "noise_val": [4], "noise_test": [5]}


def split_songs(check, rng):
    usable = check[check["readable"] & (check["duration_s"] >= MIN_DURATION_S) & (check["rms"] >= SILENCE_RMS)]
    genres = np.sort(usable["genre"].unique())

    # 100 validation songs do not divide evenly over 8 genres, so a random half
    # of the genres gives 13 songs and the other half gives 12.
    val_per_genre = dict.fromkeys(genres, VAL_SONGS // len(genres))
    for genre in rng.permutation(genres)[: VAL_SONGS % len(genres)]:
        val_per_genre[genre] += 1

    splits = {"train": [], "val": [], "eval": []}
    for genre in genres:
        track_ids = np.sort(usable.loc[usable["genre"] == genre, "track_id"].to_numpy())
        sample = rng.permutation(track_ids)[:TRACKS_PER_GENRE]
        n_val = val_per_genre[genre]
        splits["eval"].extend(sample[:EVAL_PER_GENRE])
        splits["val"].extend(sample[EVAL_PER_GENRE : EVAL_PER_GENRE + n_val])
        splits["train"].extend(sample[EVAL_PER_GENRE + n_val :])

    by_id = usable.set_index("track_id")[["genre", "path", "duration_s"]]
    return {name: by_id.loc[sorted(ids)].reset_index() for name, ids in splits.items()}


def split_noise(meta):
    meta = meta.assign(path="ESC-50-master/audio/" + meta["filename"])
    columns = ["filename", "path", "fold", "category", "src_file"]
    noise = {name: meta.loc[meta["fold"].isin(folds), columns].reset_index(drop=True)
             for name, folds in NOISE_FOLDS.items()}

    # A few recordings are cut into clips that land in different folds. Test
    # noise stays complete: the earlier split gives up its clips of that recording.
    later_sources = set(noise["noise_test"]["src_file"])
    for name in ("noise_val", "noise_train"):
        leaking = noise[name]["src_file"].isin(later_sources)
        if leaking.any():
            print(f"{name}: removed {noise[name].loc[leaking, 'filename'].tolist()}")
        noise[name] = noise[name][~leaking].reset_index(drop=True)
        later_sources |= set(noise[name]["src_file"])
    return noise


def check_splits(songs, noise):
    assert [len(songs[name]) for name in ("train", "val", "eval")] == [700, 100, 200]
    all_ids = pd.concat(songs.values())["track_id"]
    assert all_ids.is_unique, "a track is in two splits"
    assert (pd.concat(songs.values())["genre"].value_counts() == TRACKS_PER_GENRE).all()
    assert (songs["eval"]["genre"].value_counts() == EVAL_PER_GENRE).all()

    sources = [set(table["src_file"]) for table in noise.values()]
    assert not (sources[0] & sources[1] or sources[0] & sources[2] or sources[1] & sources[2]), \
        "a recording is in two noise splits"


def main():
    rng = np.random.default_rng(SEED)
    songs = split_songs(pd.read_csv(SPLITS_DIR / "fma_small_check.csv", keep_default_na=False), rng)
    noise = split_noise(pd.read_csv(ESC_DIR / "meta" / "esc50.csv"))
    check_splits(songs, noise)

    for name, table in {**songs, **noise}.items():
        table.to_csv(SPLITS_DIR / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(table)} rows")

    summary = pd.DataFrame({name: table["genre"].value_counts() for name, table in songs.items()})
    summary["total"] = summary.sum(axis=1)
    print(f"\n{summary.to_string()}")


if __name__ == "__main__":
    main()
