"""Look for duplicate or alternate releases of the same recording among the 1,000 songs.

Two independent checks, then everything flagged is kept for listening:
  1. Metadata: same artist with a similar title, or same title with the same
     full-track duration.
  2. Audio: each song becomes one log-mel vector per second. Two songs are
     flagged when several consecutive seconds match along the same diagonal,
     that is, at one constant time shift.

Writes duplicate_check/flagged_pairs.csv, copies the audio of each flagged pair
into duplicate_check/flagged_pairs/ and draws the figures in figures/duplicate_check/.
"""
import multiprocessing
import re
import shutil
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from features import SAMPLE_RATE, log_mel
from segment_selector import load_audio, mix_at_snr
from verify_data import fma_relative_path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLITS_DIR = ROOT / "splits"
OUT_DIR = ROOT / "duplicate_check"
FIGURES_DIR = ROOT / "figures" / "duplicate_check"
FEATURE_CACHE = DATA_DIR / "duplicate_check_features.npz"

SONG_SPLITS = ["train", "val", "eval"]
SECONDS = 29  # every song lasts at least 29.96 s, and 29.2 s from the last phase
PHASES = 4  # second grids starting at 0, 0.25, 0.5 and 0.75 s
# Silent seconds are left out, since silence matches any silence. Silent means
# far below the song's loudest second: a few tracks are recorded very quietly.
SILENT_BELOW_LOUDEST_DB = 40.0
SILENT_DBFS = -80.0
RUN_SECONDS = 5  # length of the matching run along a diagonal
AUDIO_THRESHOLD = 0.8  # mean cosine similarity over the run, in the gap of the score distribution
MAX_FLAGGED = 200  # above this the threshold is wrong: stop before copying audio
TITLE_SIMILARITY = 0.85
DURATION_TOLERANCE_S = 2
SEED = 6314


# ---------- features ----------

def per_second_features(audio):
    """One unit vector per second, shape (seconds, N_MELS).

    Each vector is the mean log-mel over the second, minus the song's mean
    spectrum (so a different EQ does not hide a duplicate) and minus its own
    mean level (so that only the spectral shape is compared: otherwise any two
    fades look alike). Silent seconds get a zero vector, so they never count
    as a match.
    """
    spectrogram = log_mel(audio)
    frames_per_second = spectrogram.shape[1] / (len(audio) / SAMPLE_RATE)
    seconds = int(len(audio) // SAMPLE_RATE)
    vectors = np.stack([
        spectrogram[:, round(s * frames_per_second) : round((s + 1) * frames_per_second)].mean(axis=1)
        for s in range(seconds)
    ])
    rms = np.sqrt(np.mean(audio[: seconds * SAMPLE_RATE].reshape(seconds, SAMPLE_RATE) ** 2, axis=1))
    level_db = 20 * np.log10(np.maximum(rms, 1e-10))
    active = (level_db >= level_db.max() - SILENT_BELOW_LOUDEST_DB) & (level_db >= SILENT_DBFS)
    if active.any():
        vectors -= vectors[active].mean(axis=0)
    vectors -= vectors.mean(axis=1, keepdims=True)
    vectors[~active] = 0.0
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.where(norms > 1e-8, vectors / np.maximum(norms, 1e-8), 0.0)


def phase_features(audio):
    """Features for second grids shifted by a quarter second, shape (PHASES, SECONDS, N_MELS)."""
    step = SAMPLE_RATE // PHASES
    grids = [per_second_features(audio[p * step :]) for p in range(PHASES)]
    seconds = min(SECONDS, *(len(grid) for grid in grids))
    return np.stack([grid[:seconds] for grid in grids])


def song_features(relative_path):
    return phase_features(load_audio(DATA_DIR / relative_path))


def load_features(songs, cache_file=FEATURE_CACHE):
    if cache_file.exists():
        cache = np.load(cache_file)
        if np.array_equal(cache["track_ids"], songs["track_id"].to_numpy()) and cache["features"].ndim == 4:
            return cache["features"]
    with multiprocessing.Pool() as pool:
        features = np.stack(pool.map(song_features, songs["path"], chunksize=8)).astype(np.float32)
    np.savez(cache_file, track_ids=songs["track_id"].to_numpy(), features=features)
    return features


# ---------- audio similarity ----------

def diagonal_score(similarity, run=RUN_SECONDS):
    """Best mean similarity over `run` consecutive seconds of one diagonal.

    similarity has shape (..., Ta, Tb). Returns (score, shift, start): the best
    mean, the time shift in seconds (b time = a time + shift) and the a-second
    where the run starts.
    """
    ta, tb = similarity.shape[-2:]
    best = np.full(similarity.shape[:-2], -np.inf)
    best_shift = np.zeros(similarity.shape[:-2], dtype=int)
    best_start = np.zeros(similarity.shape[:-2], dtype=int)
    for shift in range(-(ta - run), tb - run + 1):
        diagonal = np.diagonal(similarity, offset=shift, axis1=-2, axis2=-1)
        sums = np.cumsum(diagonal, axis=-1)
        sums = np.concatenate([np.zeros(sums.shape[:-1] + (1,)), sums], axis=-1)
        means = (sums[..., run:] - sums[..., :-run]) / run
        start = means.argmax(axis=-1)
        value = np.take_along_axis(means, start[..., None], axis=-1)[..., 0]
        better = value > best
        best = np.where(better, value, best)
        best_shift = np.where(better, shift, best_shift)
        best_start = np.where(better, start + max(0, -shift), best_start)
    return best, best_shift, best_start


def pair_similarity(features_a, features_b):
    """Similarity matrix of song a (phase 0) against the best-matching phase of song b.

    Returns (similarity, score, shift_s, start, diagonal): shift_s includes the
    phase offset, diagonal is the matching diagonal of the similarity matrix.
    """
    similarities = np.einsum("td,psd->pts", features_a[0], features_b)
    scores, shifts, starts = diagonal_score(similarities)
    p = int(np.argmax(scores))
    return similarities[p], float(scores[p]), shifts[p] + p / PHASES, int(starts[p]), int(shifts[p])


def all_pair_scores(features, block=50):
    """Score of every ordered pair (a against every phase of b), and the best shift."""
    n, _, seconds, dims = features.shape
    scores = np.full((n, n), -np.inf, dtype=np.float32)
    shifts = np.zeros((n, n), dtype=np.float32)
    for first in range(0, n, block):
        a = features[first : first + block, 0].reshape(-1, dims)
        for p in range(PHASES):
            b = features[:, p].reshape(-1, dims)
            similarity = (a @ b.T).reshape(-1, seconds, n, seconds).transpose(0, 2, 1, 3)
            score, shift, _ = diagonal_score(similarity)
            better = score > scores[first : first + block]
            scores[first : first + block] = np.where(better, score, scores[first : first + block])
            shifts[first : first + block] = np.where(better, shift + p / PHASES, shifts[first : first + block])
    # A pair counts once, with the better of its two directions.
    upper = scores >= scores.T
    return np.where(upper, scores, scores.T), np.where(upper, shifts, -shifts.T)


def positive_controls(songs, n=20):
    """Known duplicates: each song against an altered copy of itself.

    The copy is quieter, has background noise at 30 dB SNR (a stand-in for a
    different encoding), and starts later: 0.37 s (full overlap, off the
    second grid) or 7.37 s (the two excerpts only partly overlap).
    """
    rng = np.random.default_rng(SEED)
    noises = pd.read_csv(SPLITS_DIR / "noise_train.csv")
    rows = []
    for _, song in songs.sample(n, random_state=SEED).iterrows():
        audio = load_audio(DATA_DIR / song["path"])
        noise = load_audio(DATA_DIR / noises["path"].iloc[rng.integers(len(noises))])
        for shift_s in (0.37, 7.37):
            copy = 0.5 * audio[int(shift_s * SAMPLE_RATE) :]
            copy = mix_at_snr(copy, np.resize(noise, len(copy)), snr_db=30.0)
            _, score, _, _, _ = pair_similarity(phase_features(copy), phase_features(audio))
            rows.append({"track_id": song["track_id"], "shift_s": shift_s, "score": score})
    return pd.DataFrame(rows)


# ---------- metadata ----------

def normalize(text):
    text = str(text).lower()
    text = re.sub(r"[\(\[].*?[\)\]]", " ", text)  # (radio edit), [remastered], ...
    text = re.sub(r"\b(feat|ft|featuring)\b.*", " ", text)
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text).split())


def songs_before_cleanup():
    """The sample as first drawn, before make_splits.py swapped tracks out:
    the swaps logged in splits/excluded.csv are undone, last one first."""
    songs = pd.concat([pd.read_csv(SPLITS_DIR / f"{name}.csv").assign(split=name) for name in SONG_SPLITS],
                      ignore_index=True)
    check = pd.read_csv(SPLITS_DIR / "fma_small_check.csv").set_index("track_id")
    for swap in pd.read_csv(SPLITS_DIR / "excluded.csv").iloc[::-1].itertuples():
        row = songs.index[songs["track_id"] == swap.replaced_by][0]
        songs.loc[row, ["track_id", "path", "duration_s", "split"]] = [
            swap.track_id, fma_relative_path(swap.track_id), check.loc[swap.track_id, "duration_s"], swap.split]
    # Same order as load_songs (train, val, eval, each by track id), so that the
    # positive controls are drawn from the same songs as in the original run.
    order = songs["split"].map(SONG_SPLITS.index)
    return songs.assign(order=order).sort_values(["order", "track_id"], ignore_index=True).drop(columns="order")


def load_songs(songs=None):
    if songs is None:
        songs = pd.concat([pd.read_csv(SPLITS_DIR / f"{name}.csv").assign(split=name) for name in SONG_SPLITS],
                          ignore_index=True)
    tracks = pd.read_csv(DATA_DIR / "fma_metadata" / "tracks.csv", index_col=0, header=[0, 1], low_memory=False)
    info = tracks.loc[songs["track_id"]]
    return songs.assign(
        artist=info[("artist", "name")].to_numpy(),
        title=info[("track", "title")].to_numpy(),
        album=info[("album", "title")].to_numpy(),
        full_duration_s=info[("track", "duration")].to_numpy(),
    )


def metadata_pairs(songs):
    artist = songs["artist"].map(normalize)
    title = songs["title"].map(normalize)
    pairs = {}
    for i, j in combinations(range(len(songs)), 2):
        if artist[i] == artist[j] and title[i] and title[j]:
            if SequenceMatcher(None, title[i], title[j]).ratio() >= TITLE_SIMILARITY:
                pairs[(i, j)] = "same artist, similar title"
        elif title[i] and title[i] == title[j]:
            if abs(songs["full_duration_s"][i] - songs["full_duration_s"][j]) <= DURATION_TOLERANCE_S:
                pairs[(i, j)] = "same title and full duration"
    return pairs


def artist_overlap(songs):
    artist = songs["artist"].map(normalize)
    dev_artists = set(artist[songs["split"] != "eval"])
    eval_artists = set(artist[songs["split"] == "eval"])
    shared = dev_artists & eval_artists
    eval_songs = int(((songs["split"] == "eval") & artist.isin(shared)).sum())
    return len(shared), eval_songs


# ---------- outputs ----------

def previous_verdicts(path):
    """Rows of an earlier flagged_pairs.csv that have a verdict typed by hand,
    keyed by the unordered pair of track ids, so that rerunning the check does
    not erase them. make_splits.py reads these verdicts."""
    if not path.exists():
        return {}
    old = pd.read_csv(path, dtype={"verdict": str}, keep_default_na=False)
    old["verdict"] = old["verdict"].str.strip()
    return {frozenset((int(row["track_a"]), int(row["track_b"]))): row
            for _, row in old.iterrows() if row["verdict"]}


def save_flagged(songs, flagged, scores, shifts):
    csv_path = OUT_DIR / "flagged_pairs.csv"
    previous = previous_verdicts(csv_path)
    verdicts = {pair: row["verdict"] for pair, row in previous.items()}
    # A pair that already has a verdict stays in the list even if it is no
    # longer flagged, or if make_splits.py has since swapped one of its tracks
    # out of the sample (then its earlier row is kept as it was).
    index = {int(track_id): i for i, track_id in enumerate(songs["track_id"])}
    flagged = dict(flagged)
    removed_rows = []
    for pair, row in previous.items():
        if all(track_id in index for track_id in pair):
            i, j = sorted(index[track_id] for track_id in pair)
            flagged.setdefault((i, j), "no longer flagged, kept for its verdict")
        else:
            row = row.copy()
            for side in ("a", "b"):
                if int(row[f"track_{side}"]) not in index:
                    row[f"split_{side}"] = "removed"
            row["flagged_by"] = "track removed from the sample (splits/excluded.csv), kept for its verdict"
            removed_rows.append(row.to_dict())

    rows = []
    for (i, j), reason in sorted(flagged.items(), key=lambda item: -scores[item[0]]):
        a, b = songs.iloc[i], songs.iloc[j]
        rows.append({
            "track_a": a["track_id"], "track_b": b["track_id"],
            "split_a": a["split"], "split_b": b["split"],
            "cross_split": (a["split"] == "eval") != (b["split"] == "eval"),
            "genre_a": a["genre"], "genre_b": b["genre"],
            "artist_a": a["artist"], "artist_b": b["artist"],
            "title_a": a["title"], "title_b": b["title"],
            "flagged_by": reason,
            "audio_score": round(float(scores[i, j]), 3),
            "audio_shift_s": round(float(shifts[i, j]), 2),
            # Filled in by hand after listening: same, partial, different or unsure.
            "verdict": verdicts.get(frozenset((int(a["track_id"]), int(b["track_id"]))), ""),
        })
    table = pd.DataFrame(rows + removed_rows, columns=list(rows[0]) if rows else None)
    OUT_DIR.mkdir(exist_ok=True)
    table.to_csv(csv_path, index=False)
    if verdicts:
        print(f"kept {len(verdicts)} verdict(s) from the previous flagged_pairs.csv, "
              f"{len(removed_rows)} of them on pairs with a track swapped out of the sample")

    pairs_dir = OUT_DIR / "flagged_pairs"
    if pairs_dir.exists():
        shutil.rmtree(pairs_dir)
    for number, row in enumerate(table.itertuples(), 1):
        folder = pairs_dir / f"pair_{number:02d}_{row.track_a}_{row.track_b}"
        folder.mkdir(parents=True)
        for track_id, split in ((row.track_a, row.split_a), (row.track_b, row.split_b)):
            shutil.copy(DATA_DIR / fma_relative_path(int(track_id)), folder / f"{track_id}_{split}.mp3")
    return table


def before_cleanup_figure():
    """Score histogram of the sample as first drawn, duplicates included, for the report."""
    import plots

    songs = load_songs(songs_before_cleanup())
    features = load_features(songs, DATA_DIR / "duplicate_check_features_before_cleanup.npz")
    scores, _ = all_pair_scores(features)
    pair_scores = scores[np.triu_indices(len(songs), k=1)]
    controls = positive_controls(songs)
    print(f"before cleanup: {(pair_scores >= AUDIO_THRESHOLD).sum()} song pairs >= {AUDIO_THRESHOLD}, "
          f"controls detected {(controls['score'] >= AUDIO_THRESHOLD).sum()}/{len(controls)}")
    plots.score_distribution(pair_scores, controls["score"].to_numpy(), AUDIO_THRESHOLD,
                             FIGURES_DIR / "score_distribution_before_cleanup.png")


def main():
    songs = load_songs()
    print(f"songs: {len(songs)}, pairs: {len(songs) * (len(songs) - 1) // 2}")

    from_metadata = metadata_pairs(songs)
    shared_artists, eval_songs_with_dev_artist = artist_overlap(songs)
    print(f"metadata candidates: {len(from_metadata)}")
    print(f"artists in both development and evaluation: {shared_artists} "
          f"({eval_songs_with_dev_artist} evaluation songs)")

    features = load_features(songs)
    scores, shifts = all_pair_scores(features)
    upper = np.triu_indices(len(songs), k=1)
    pair_scores = scores[upper]
    from_audio = {(int(i), int(j)): "audio" for i, j in zip(*upper) if scores[i, j] >= AUDIO_THRESHOLD}
    print(f"audio scores: median {np.median(pair_scores):.3f}, 99.99th percentile "
          f"{np.percentile(pair_scores, 99.99):.3f}, max {pair_scores.max():.3f}")
    print(f"top 30 audio scores: {np.round(np.sort(pair_scores)[::-1][:30], 3).tolist()}")
    print(f"audio candidates (score >= {AUDIO_THRESHOLD}): {len(from_audio)}")

    controls = positive_controls(songs)
    print(f"positive controls: min {controls['score'].min():.3f}, median {controls['score'].median():.3f}, "
          f"detected {(controls['score'] >= AUDIO_THRESHOLD).sum()}/{len(controls)}")
    print(controls.groupby("shift_s")["score"].describe().to_string())

    flagged = dict(from_audio)
    for pair, reason in from_metadata.items():
        flagged[pair] = f"{flagged[pair]} + metadata ({reason})" if pair in flagged else f"metadata ({reason})"
    if len(flagged) > MAX_FLAGGED:
        raise SystemExit(f"{len(flagged)} flagged pairs: too many to listen to, raise AUDIO_THRESHOLD")
    table = save_flagged(songs, flagged, scores, shifts)
    print(f"flagged pairs: {len(table)}, across the development/evaluation boundary: "
          f"{int(table['cross_split'].sum()) if len(table) else 0}")
    if len(table):
        print(table[["track_a", "track_b", "split_a", "split_b", "artist_a", "artist_b", "title_a", "title_b",
                     "flagged_by", "audio_score", "audio_shift_s"]].to_string())

    import plots
    plots.duplicate_check_figures(songs, features, scores, pair_scores, controls, table, AUDIO_THRESHOLD, FIGURES_DIR)


if __name__ == "__main__":
    import sys

    before_cleanup_figure() if "--before-cleanup" in sys.argv else main()
