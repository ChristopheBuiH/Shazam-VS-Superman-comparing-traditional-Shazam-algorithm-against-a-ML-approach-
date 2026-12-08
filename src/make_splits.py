"""Build the song split (700/100/200, 125 tracks per genre) and the noise split.

Run verify_data.py first. Writes the lists to splits/:
    train.csv, val.csv, eval.csv
    noise_train.csv (folds 1-3), noise_val.csv (fold 4), noise_test.csv (fold 5)
    excluded.csv: the tracks swapped out of the sample, why, and their replacement

Tracks are swapped out when their artist is in EXCLUDED_ARTISTS, or when they
duplicate another sampled track according to the verdicts written by hand in
duplicate_check/flagged_pairs.csv (same, partial or unsure: one copy goes).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ESC_DIR = ROOT / "data" / "ESC-50-master"
SPLITS_DIR = ROOT / "splits"

SEED = 6314
TRACKS_PER_GENRE = 125
EVAL_PER_GENRE = 25
VAL_SONGS = 100
MIN_DURATION_S = 29.0
SILENCE_RMS = 1e-4
NOISE_FOLDS = {"noise_train": [1, 2, 3], "noise_val": [4], "noise_test": [5]}
SPLIT_ORDER = ["train", "val", "eval"]

# Curation: heavily distorted experimental noise with vocal chops, judged
# unsuitable as music samples after listening. Matched anywhere in the artist
# name, so collaborations are excluded too.
EXCLUDED_ARTISTS = ["ODOR BABY"]
VERDICTS_FILE = ROOT / "duplicate_check" / "flagged_pairs.csv"
REMOVE_ONE_OF = ["same", "partial", "unsure"]  # verdicts for which one of the two tracks goes


def excluded_artist_tracks():
    """Track ids of the artists in EXCLUDED_ARTISTS, collaborations included."""
    tracks = pd.read_csv(ROOT / "data" / "fma_metadata" / "tracks.csv", index_col=0, header=[0, 1], low_memory=False)
    artist = tracks[("artist", "name")].fillna("").str.lower()
    return {int(track_id): f"excluded artist ({name})"
            for name in EXCLUDED_ARTISTS for track_id in artist.index[artist.str.contains(name.lower(), regex=False)]}


def duplicate_pairs():
    """(track_a, track_b, verdict) for every pair judged same, partial or unsure by listening."""
    if not VERDICTS_FILE.exists():
        print(f"no {VERDICTS_FILE.name}: no duplicates removed")
        return []
    table = pd.read_csv(VERDICTS_FILE, keep_default_na=False)
    verdicts = table["verdict"].str.strip().str.lower()
    unknown = sorted(set(verdicts) - set(REMOVE_ONE_OF) - {"different", ""})
    assert not unknown, f"unknown verdicts in {VERDICTS_FILE.name}: {unknown}"
    if (verdicts == "").any():
        print(f"warning: {(verdicts == '').sum()} flagged pair(s) without a verdict are ignored")
    keep = verdicts.isin(REMOVE_ONE_OF)
    return list(zip(table.loc[keep, "track_a"].astype(int), table.loc[keep, "track_b"].astype(int), verdicts[keep]))


def split_songs(check, rng):
    """Draw 125 tracks per genre and split them; then swap out excluded tracks.

    Each genre's tracks are shuffled once. The first 125 form the sample (eval,
    then val, then train). An excluded track gives its place, and so its split,
    to the next unused track of the same shuffled order, so every other track
    stays where it was.
    """
    usable = check[check["readable"] & (check["duration_s"] >= MIN_DURATION_S) & (check["rms"] >= SILENCE_RMS)]
    genres = np.sort(usable["genre"].unique())

    # 100 validation songs do not divide evenly over 8 genres, so a random half
    # of the genres gives 13 songs and the other half gives 12.
    val_per_genre = dict.fromkeys(genres, VAL_SONGS // len(genres))
    for genre in rng.permutation(genres)[: VAL_SONGS % len(genres)]:
        val_per_genre[genre] += 1

    order, slots = {}, {}  # per genre: shuffled track ids; sample position -> (split, track id)
    for genre in genres:
        track_ids = np.sort(usable.loc[usable["genre"] == genre, "track_id"].to_numpy())
        order[genre] = [int(t) for t in rng.permutation(track_ids)]
        n_val = val_per_genre[genre]
        names = ["eval"] * EVAL_PER_GENRE + ["val"] * n_val + ["train"] * (TRACKS_PER_GENRE - EVAL_PER_GENRE - n_val)
        slots[genre] = [[name, track_id] for name, track_id in zip(names, order[genre])]

    excluded = excluded_artist_tracks()
    duplicates = duplicate_pairs()
    log = []
    # Replacements can be excluded in turn (or duplicate a track already in), so repeat until stable.
    while True:
        for genre in genres:
            used = {track_id for _, track_id in slots[genre]}
            candidates = (t for t in order[genre] if t not in used and t not in excluded)
            for slot in slots[genre]:
                if slot[1] in excluded:
                    new = next(candidates)
                    log.append({"track_id": slot[1], "genre": genre, "split": slot[0],
                                "reason": excluded[slot[1]], "replaced_by": new})
                    slot[1] = new
                    used.add(new)
        split_of = {track_id: name for genre in genres for name, track_id in slots[genre]}
        new_exclusions = {}
        for a, b, verdict in duplicates:
            if a in split_of and b in split_of:
                # Keep the copy in the later split (eval > val > train); between
                # equals, keep the older upload (lower track id).
                drop = max((a, b), key=lambda t: (-SPLIT_ORDER.index(split_of[t]), t))
                new_exclusions[drop] = f"{verdict} duplicate of {a if drop == b else b}"
        if not new_exclusions:
            break
        excluded.update(new_exclusions)

    by_id = usable.set_index("track_id")[["genre", "path", "duration_s"]]
    splits = {name: sorted(t for genre in genres for split, t in slots[genre] if split == name)
              for name in SPLIT_ORDER}
    return {name: by_id.loc[ids].reset_index() for name, ids in splits.items()}, pd.DataFrame(log), excluded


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


def check_splits(songs, noise, excluded):
    assert [len(songs[name]) for name in ("train", "val", "eval")] == [700, 100, 200]
    all_ids = pd.concat(songs.values())["track_id"]
    assert all_ids.is_unique, "a track is in two splits"
    assert not set(all_ids) & set(excluded), "an excluded track is still in the sample"
    assert (pd.concat(songs.values())["genre"].value_counts() == TRACKS_PER_GENRE).all()
    assert (songs["eval"]["genre"].value_counts() == EVAL_PER_GENRE).all()

    sources = [set(table["src_file"]) for table in noise.values()]
    assert not (sources[0] & sources[1] or sources[0] & sources[2] or sources[1] & sources[2]), \
        "a recording is in two noise splits"


def main():
    rng = np.random.default_rng(SEED)
    songs, swapped, excluded = split_songs(
        pd.read_csv(SPLITS_DIR / "fma_small_check.csv", keep_default_na=False), rng)
    noise = split_noise(pd.read_csv(ESC_DIR / "meta" / "esc50.csv"))
    check_splits(songs, noise, excluded)

    for name, table in {**songs, **noise, "excluded": swapped}.items():
        table.to_csv(SPLITS_DIR / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(table)} rows")
    if len(swapped):
        print(f"\nswapped out of the sample:\n{swapped.to_string(index=False)}")

    summary = pd.DataFrame({name: table["genre"].value_counts() for name, table in songs.items()})
    summary["total"] = summary.sum(axis=1)
    print(f"\n{summary.to_string()}")


if __name__ == "__main__":
    main()
