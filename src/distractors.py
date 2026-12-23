"""Test 2 (hypothesis 1): does tuned Shazam lose more accuracy than the CNN as the database grows?

The 100 validation songs are indexed together with 0, 500 or 2,000 distractor songs:
FMA-small tracks outside our 1,000-song sample (and outside excluded.csv), that pass the
same readability, length and silence checks, and whose artist is not one of the
validation songs' artists (so that no unlabelled duplicate of a validation song is
added). They are drawn 250 per genre (seed 6314) and ordered round-robin over the
genres, so every prefix is genre-balanced. No evaluation song is touched.

The same 3,000 queries (validation and harder set) are run against each index with
untuned and tuned Shazam and CNN runs 1 and 2. Accuracy only; nothing is timed.

    python src/distractors.py   (in .venv-dml: needs torch)
        -> splits/distractors.csv
           data/cache/distractors/   (fingerprints and embeddings of the distractors)
           results/distractors/summary.csv, results/distractors/queries.csv

One more CNN run, on the same distractors and queries (added 2026-12-09 for the retraining
plan; the results above are not touched):

    python src/distractors.py cnn run3 [threads]
        -> data/cache/distractors/cnn_run3/chunk_XX.npz   (its embeddings, 250 songs per chunk:
                                                          an interrupted run resumes at the next chunk)
           results/distractors/run3/summary.csv, results/distractors/run3/queries.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import shazam
from cnn_index import INDEX_HOP_S, SEGMENT_SAMPLES, checkpoint_path
from evaluate import POSITION_TOLERANCE_S, UNTUNED
from features import SAMPLE_RATE, log_mel
from model import FingerprintEncoder
from queries import load_queries, load_query
from segment_selector import DATA_DIR, load_audio

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "distractors"
OUT = ROOT / "results" / "distractors"
N_DISTRACTORS = 2000
SIZES = [0, 500, 2000]
SEED = 6314
CHUNK = 250
THREADS = 6
MIN_DURATION_S, SILENCE_RMS = 29.0, 1e-4
SHAZAM_CONFIGS = {"shazam_untuned": UNTUNED, "shazam": {"PEAK_TIME_RADIUS": 2, "PEAK_FREQ_RADIUS": 4}}
RUNS = ["run1", "run2"]


# ---------- choosing the distractors ----------

def choose():
    path = ROOT / "splits" / "distractors.csv"
    if path.exists():
        return pd.read_csv(path)
    check = pd.read_csv(ROOT / "splits" / "fma_small_check.csv")
    usable = check[check["readable"] & (check["duration_s"] >= MIN_DURATION_S) & (check["rms"] >= SILENCE_RMS)]
    used = set()
    for split in ["train", "val", "eval"]:
        used |= set(pd.read_csv(ROOT / "splits" / f"{split}.csv")["track_id"])
    excluded = pd.read_csv(ROOT / "splits" / "excluded.csv")
    used |= set(excluded["track_id"]) | set(excluded["replaced_by"].dropna().astype(int))
    tracks = pd.read_csv(ROOT / "data" / "fma_metadata" / "tracks.csv", index_col=0, header=[0, 1], low_memory=False)
    artist = tracks[("artist", "name")].fillna("").str.strip().str.lower()
    val_artists = set(artist.reindex(pd.read_csv(ROOT / "splits" / "val.csv")["track_id"]))
    candidates = usable[~usable["track_id"].isin(used)].copy()
    candidates["artist"] = artist.reindex(candidates["track_id"]).to_numpy()
    candidates = candidates[~candidates["artist"].isin(val_artists) & ~candidates["artist"].str.contains("odor baby")]
    rng = np.random.default_rng([SEED, 7])
    per_genre = N_DISTRACTORS // candidates["genre"].nunique()
    picks = {g: group.iloc[rng.permutation(len(group))[:per_genre]] for g, group in candidates.groupby("genre")}
    order = [picks[g].iloc[i] for i in range(per_genre) for g in sorted(picks)]  # round-robin over genres
    table = pd.DataFrame(order)[["track_id", "genre", "path", "artist", "duration_s"]].reset_index(drop=True)
    table.to_csv(path, index=False)
    print(f"{len(table)} distractors from {len(candidates)} candidates -> {path.relative_to(ROOT)}", flush=True)
    return table


# ---------- fingerprints and embeddings, song by song ----------

def load_models():
    models = {}
    for run in RUNS:
        model = FingerprintEncoder()
        model.load_state_dict(torch.load(checkpoint_path(run), map_location="cpu", weights_only=False)["model"])
        models[run] = model.eval()
    return models


def song_features(audio, models):
    """Shazam (hashes, anchor frames) per configuration, and CNN embeddings per run, of one song."""
    out = {}
    for name, params in SHAZAM_CONFIGS.items():
        for key, value in params.items():
            setattr(shazam, key, value)
        hashes, anchors, _, _, _ = shazam.fingerprint(audio)
        out[name] = (hashes.astype(np.uint32), anchors.astype(np.uint16))
    hop = int(INDEX_HOP_S * SAMPLE_RATE)
    starts = range(0, len(audio) - SEGMENT_SAMPLES + 1, hop)
    segments = torch.from_numpy(np.stack([log_mel(audio[s : s + SEGMENT_SAMPLES]) for s in starts])[:, None])
    with torch.no_grad():
        for run, model in models.items():
            out[run] = model(segments).numpy().astype(np.float32)
    return out


def save_chunk(path, songs):
    data = {}
    for name in SHAZAM_CONFIGS:
        data[f"{name}_hashes"] = np.concatenate([s[name][0] for s in songs])
        data[f"{name}_times"] = np.concatenate([s[name][1] for s in songs])
        data[f"{name}_counts"] = np.array([len(s[name][0]) for s in songs])
    for run in RUNS:
        data[f"{run}_emb"] = np.concatenate([s[run] for s in songs])
        data[f"{run}_counts"] = np.array([len(s[run]) for s in songs])
    np.savez(path, **data)


def build(table, models):
    """Distractor features, cached in chunks of CHUNK songs (an interrupted build resumes)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for c in range(0, len(table), CHUNK):
        path = CACHE / f"chunk_{c // CHUNK:02d}.npz"
        if path.exists():
            continue
        songs = [song_features(load_audio(DATA_DIR / p), models) for p in table["path"].iloc[c : c + CHUNK]]
        save_chunk(path, songs)
        print(f"distractors {c + len(songs)}/{len(table)} ({(time.time() - start) / 60:.1f} min)", flush=True)


def load_chunks(n):
    """Per-song lists of the first n distractors' features."""
    songs = {name: [] for name in list(SHAZAM_CONFIGS) + RUNS}
    for c in range(0, n, CHUNK):
        # Read every array once: indexing an NpzFile reads the array from disk again each time.
        data = dict(np.load(CACHE / f"chunk_{c // CHUNK:02d}.npz"))
        for name in SHAZAM_CONFIGS:
            hashes, times, counts = data[f"{name}_hashes"], data[f"{name}_times"], data[f"{name}_counts"]
            ends = np.cumsum(counts)
            songs[name] += [(hashes[a:b], times[a:b]) for a, b in zip(ends - counts, ends)]
        for run in RUNS:
            emb, counts = data[f"{run}_emb"], data[f"{run}_counts"]
            ends = np.cumsum(counts)
            songs[run] += [emb[a:b] for a, b in zip(ends - counts, ends)]
    return {name: values[:n] for name, values in songs.items()}


# ---------- evaluation ----------

def shazam_index(track_ids, fingerprints):
    """A ShazamIndex built from precomputed (hashes, anchor times) per song."""
    index = shazam.ShazamIndex.__new__(shazam.ShazamIndex)
    index.track_ids = np.asarray(track_ids)
    hashes = np.concatenate([h for h, _ in fingerprints])
    order = np.argsort(hashes, kind="stable")
    index.hashes = hashes[order]
    index.songs = np.concatenate([np.full(len(h), i, np.uint16) for i, (h, _) in enumerate(fingerprints)])[order]
    index.times = np.concatenate([t for _, t in fingerprints])[order]
    index.max_time = int(index.times.max()) + 1
    return index


def run_shazam(name, index, queries, audios):
    for key, value in SHAZAM_CONFIGS[name].items():
        setattr(shazam, key, value)
    rows = []
    for (_, q), audio in zip(queries.iterrows(), audios):
        r = index.identify(audio)
        true_at = np.flatnonzero(r["ranking"] == q["track_id"])[0]
        answered = r["scores"][0] > 0
        hit = bool(answered and r["ranking"][0] == q["track_id"])
        rows.append({"hit": hit,
                     "position_hit": hit and abs(r["start_s"][0] - q["start_s"]) <= POSITION_TOLERANCE_S,
                     "rank_of_true": true_at + 1 if r["scores"][true_at] > 0 else np.nan,
                     "true_score": r["scores"][true_at],
                     "best_wrong_score": r["scores"][0] if not hit else (r["scores"][1] if len(r["scores"]) > 1 else 0)})
    return pd.DataFrame(rows)


def run_cnn(query_emb, embeddings, track_ids, queries):
    """Exact search of every query over the given per-song embeddings (as cnn_index.CnnIndex)."""
    counts = np.array([len(e) for e in embeddings])
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    index = np.concatenate(embeddings)
    song_of = np.repeat(np.arange(len(embeddings)), counts)
    start_of = np.concatenate([np.arange(c) * INDEX_HOP_S for c in counts])
    column = {t: i for i, t in enumerate(track_ids)}
    rows = []
    for a in range(0, len(query_emb), 200):
        sims = query_emb[a : a + 200] @ index.T
        best = sims.argmax(axis=1)
        song_scores = np.maximum.reduceat(sims, offsets, axis=1)
        for i, b in enumerate(best):
            q = queries.iloc[a + i]
            true = column[q["track_id"]]
            hit = song_of[b] == true
            rows.append({"hit": bool(hit),
                         "position_hit": bool(hit and abs(start_of[b] - q["start_s"]) <= POSITION_TOLERANCE_S),
                         "rank_of_true": int(1 + (song_scores[i] > song_scores[i, true]).sum()),
                         "true_score": float(song_scores[i, true]),
                         "best_wrong_score": float(np.delete(song_scores[i], true).max())})
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(THREADS)
    table = choose()
    models = load_models()
    build(table, models)

    val = pd.read_csv(ROOT / "splits" / "val.csv")
    val_feats = [song_features(load_audio(DATA_DIR / p), models) for p in val["path"]]
    queries = pd.concat([load_queries("val").assign(set="val"), load_queries("val_hard").assign(set="val_hard")],
                        ignore_index=True)
    order = queries.sort_values(["path", "query_id"]).index
    audios = [None] * len(queries)
    for i in order:
        audios[i] = load_query(queries.loc[i])
    with torch.no_grad():
        query_emb = {run: torch.cat([models[run](torch.from_numpy(np.stack([log_mel(a) for a in audios[s : s + 256]])[:, None]))
                                     for s in range(0, len(audios), 256)]).numpy() for run in RUNS}
    print("queries embedded", flush=True)

    distractors = load_chunks(max(SIZES))
    track_ids = list(val["track_id"]) + list(table["track_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    per_query = []
    for k in SIZES:
        ids = track_ids[: len(val) + k]
        for name in SHAZAM_CONFIGS:
            index = shazam_index(ids, [f[name] for f in val_feats] + distractors[name][:k])
            r = run_shazam(name, index, queries, audios)
            per_query.append(pd.concat([queries[["query_id", "set", "excerpt_id", "track_id", "snr_db"]], r], axis=1)
                             .assign(system=name, distractors=k, index_mb=index.hashes.nbytes * 2 / 1e6))
            del index
            print(f"{name} with {k} distractors: recall@1 {per_query[-1]['hit'].mean():.3f}", flush=True)
        for run in RUNS:
            r = run_cnn(query_emb[run], [f[run] for f in val_feats] + distractors[run][:k], ids, queries)
            per_query.append(pd.concat([queries[["query_id", "set", "excerpt_id", "track_id", "snr_db"]], r], axis=1)
                             .assign(system=f"cnn_{run}", distractors=k))
            print(f"cnn_{run} with {k} distractors: recall@1 {per_query[-1]['hit'].mean():.3f}", flush=True)
    results = pd.concat(per_query, ignore_index=True)
    results.to_csv(OUT / "queries.csv", index=False)
    results["snr"] = results["snr_db"].map(lambda v: "clean" if np.isnan(v) else f"{v:g} dB")
    summary = (results.groupby(["system", "distractors", "snr"])
               .agg(queries=("hit", "size"), recall_at_1=("hit", "mean"), position_accuracy=("position_hit", "mean"),
                    recall_at_5=("rank_of_true", lambda r: (r <= 5).mean()),
                    true_score_median=("true_score", "median"), best_wrong_median=("best_wrong_score", "median"))
               .reset_index())
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(), flush=True)


def summarize(results):
    results = results.copy()
    results["snr"] = results["snr_db"].map(lambda v: "clean" if np.isnan(v) else f"{v:g} dB")
    return (results.groupby(["system", "distractors", "snr"])
            .agg(queries=("hit", "size"), recall_at_1=("hit", "mean"), position_accuracy=("position_hit", "mean"),
                 recall_at_5=("rank_of_true", lambda r: (r <= 5).mean()),
                 true_score_median=("true_score", "median"), best_wrong_median=("best_wrong_score", "median"))
            .reset_index())


def embed_songs(model, audios):
    """Embeddings of every 1 s segment (every INDEX_HOP_S) of each song."""
    hop = int(INDEX_HOP_S * SAMPLE_RATE)
    out = []
    with torch.no_grad():
        for audio in audios:
            starts = range(0, len(audio) - SEGMENT_SAMPLES + 1, hop)
            segments = torch.from_numpy(np.stack([log_mel(audio[s : s + SEGMENT_SAMPLES]) for s in starts])[:, None])
            out.append(model(segments).numpy().astype(np.float32))
    return out


def cnn_only(run, threads=THREADS):
    """Test 2 for one more CNN run, on the same distractors and the same 3,000 queries.

    Interruptible: the distractor embeddings are cached in chunks of CHUNK songs; a rerun skips
    the chunks already saved. The results are written at the end, atomically."""
    torch.set_num_threads(int(threads))
    table = choose()
    model = FingerprintEncoder()
    model.load_state_dict(torch.load(checkpoint_path(run), map_location="cpu", weights_only=False)["model"])
    model.eval()
    cache = CACHE / f"cnn_{run}"
    cache.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for c in range(0, len(table), CHUNK):
        path = cache / f"chunk_{c // CHUNK:02d}.npz"
        if path.exists():
            continue
        emb = embed_songs(model, [load_audio(DATA_DIR / p) for p in table["path"].iloc[c : c + CHUNK]])
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, emb=np.concatenate(emb), counts=np.array([len(e) for e in emb]))
        tmp.replace(path)
        print(f"{run}: distractors {min(c + CHUNK, len(table))}/{len(table)} ({(time.time() - start) / 60:.1f} min)",
              flush=True)
    distractors = []
    for c in range(0, len(table), CHUNK):
        data = dict(np.load(cache / f"chunk_{c // CHUNK:02d}.npz"))
        ends = np.cumsum(data["counts"])
        distractors += [data["emb"][a:b] for a, b in zip(ends - data["counts"], ends)]

    val = pd.read_csv(ROOT / "splits" / "val.csv")
    val_emb = embed_songs(model, [load_audio(DATA_DIR / p) for p in val["path"]])
    queries = pd.concat([load_queries("val").assign(set="val"), load_queries("val_hard").assign(set="val_hard")],
                        ignore_index=True)
    features = np.empty((len(queries), 1, 256, 32), dtype=np.float32)
    for i in queries.sort_values(["path", "query_id"]).index:
        features[i, 0] = log_mel(load_query(queries.loc[i]))
    with torch.no_grad():
        query_emb = torch.cat([model(torch.from_numpy(features[s : s + 256])) for s in range(0, len(features), 256)]).numpy()
    print(f"{run}: queries embedded", flush=True)

    track_ids = list(val["track_id"]) + list(table["track_id"])
    per_query = []
    for k in SIZES:
        r = run_cnn(query_emb, val_emb + distractors[:k], track_ids[: len(val) + k], queries)
        per_query.append(pd.concat([queries[["query_id", "set", "excerpt_id", "track_id", "snr_db"]], r], axis=1)
                         .assign(system=f"cnn_{run}", distractors=k))
        print(f"cnn_{run} with {k} distractors: recall@1 {per_query[-1]['hit'].mean():.3f}", flush=True)
    results = pd.concat(per_query, ignore_index=True)
    out = OUT / run
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(results)
    for name, frame in [("queries.csv", results), ("summary.csv", summary)]:  # summary last: it marks completion
        tmp = out / (name + ".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(out / name)
    print(summary.to_string(), flush=True)


def figure():
    """a, b. Recall@1 against index size, at 10/5/0 dB and at -5/-10 dB. c. At -10 dB, the right
    song's score against the best wrong song's, relative to the right song's (both systems' scales differ)."""
    from plots import BLUE, GRID, ORANGE, TEXT, TEXT_SECONDARY, plt
    q = pd.read_csv(OUT / "queries.csv")
    systems = [("shazam_untuned", "Shazam (untuned)", "#8a8984", "--"), ("shazam", "Shazam (tuned)", "#4d4c48", "-"),
               ("cnn_run1", "CNN run 1", BLUE, "-"), ("cnn_run2", "CNN run 2", ORANGE, "-")]
    songs = {k: 100 + k for k in SIZES}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, (label, mask) in zip(axes[:2], [("a. Noise at 10, 5 and 0 dB", q["snr_db"] >= 0),
                                            ("b. Noise at −5 and −10 dB", q["snr_db"] < 0)]):
        for name, text, color, style in systems:
            r = q[mask & (q["system"] == name)].groupby("distractors")["hit"].mean()
            ax.plot([songs[k] for k in r.index], 100 * r.values, style, color=color, marker="o", linewidth=2, label=text)
            ax.text(songs[SIZES[-1]] * 1.08, 100 * r.values[-1], f"{100 * r.values[-1]:.0f}", va="center", fontsize=8.5,
                    color=color)
        ax.set_xscale("log")
        ax.set_xticks([songs[k] for k in SIZES], [f"{songs[k]:,}" for k in SIZES])
        ax.minorticks_off()
        ax.set_xlim(85, 3000)
        ax.set_xlabel("Songs in the index (100 validation + distractors)")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(label, loc="left")
    axes[0].set_ylabel("Recall@1 (%)")
    axes[0].set_ylim(80, 100)
    axes[1].set_ylim(35, 80)
    axes[0].legend(frameon=False, loc="lower left", fontsize=8.5)

    ax = axes[2]
    hard = q[q["snr_db"] == -10]
    for i, (name, text, color, _) in enumerate(systems[1:]):
        g = hard[hard["system"] == name].groupby("distractors")
        true, wrong = g["true_score"].median(), g["best_wrong_score"].median()
        ratio = wrong / true
        ax.plot([songs[k] for k in ratio.index], 100 * ratio.values, color=color, marker="o", linewidth=2, label=text)
        unit = "hashes" if name == "shazam" else "similarity"
        ax.text(songs[SIZES[-1]] * 1.08, 100 * ratio.values[-1],
                f"{wrong.values[0]:.2g} → {wrong.values[-1]:.2g}\nvs. {true.values[-1]:.2g} ({unit})", va="center",
                fontsize=7.5, color=color)
    ax.axhline(100, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    ax.text(90, 101, "best wrong song = right song", fontsize=8, color=TEXT_SECONDARY, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks([songs[k] for k in SIZES], [f"{songs[k]:,}" for k in SIZES])
    ax.minorticks_off()
    ax.set_xlim(85, 9000)
    ax.set_ylim(55, 122)
    ax.set_xlabel("Songs in the index")
    ax.set_ylabel("Best wrong song / right song, medians (%)")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("c. At −10 dB: best wrong vs. right song", loc="left")
    out = ROOT / "figures" / "discussion"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "database_size_test.png")
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "cnn":
        sys.exit(cnn_only(*sys.argv[2:]))
    sys.exit(main())
