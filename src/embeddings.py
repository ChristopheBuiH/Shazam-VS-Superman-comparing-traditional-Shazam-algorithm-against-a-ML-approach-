"""What the CNN fingerprints look like: the same views for runs 1 and 2, A (run3) and C (run3_triplet).

Added 2026-12-11 to see why the CNN crowds in a large database. Nothing is trained and no
existing result is rewritten: each kept checkpoint (best.pt) embeds the 100 validation songs
(one fingerprint per 1 s segment, every 0.5 s, as in cnn_index.py) and the 3,000 validation
queries (val + val_hard, rebuilt as in distractors.py). The 2,000 distractors' fingerprints
come from test 2's cache (data/cache/distractors/).

The fingerprints have unit length, so cosine similarity and L2 distance rank everything the
same way (|a - b|^2 = 2 - 2 cos); every score below is a cosine.

    python src/embeddings.py         embed the runs not done yet (CPU), check them, draw the figures
    python src/embeddings.py plot    figures only

    -> results/embeddings/<run>.npz          fingerprints of the validation segments and queries,
                                             random-pair similarities, PCA eigenvalues
       results/embeddings/<run>_queries.csv  per query: right song, own segment, best wrong song
                                             (100 and 2,100 songs), best other moment of the right song
       results/embeddings/summary.csv
       figures/embeddings/*.png   (slide_scores_and_songs.png: the deck's combined figure)

Check: with 0 and 2,000 distractors, hits and scores must match test 2's results/distractors/.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cnn_index import INDEX_HOP_S, checkpoint_path
from distractors import CACHE, CHUNK, choose, embed_songs
from features import log_mel
from model import FingerprintEncoder
from queries import load_queries, load_query
from segment_selector import DATA_DIR, load_audio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "embeddings"
FIGURES = ROOT / "figures" / "embeddings"
RUNS = [  # run, label, colour (as in retrain_figures.py)
    ("run1", "CNN run 1", "#8a8984"),
    ("run2", "CNN run 2", "#eb6834"),
    ("run3", "A: NT-Xent, 640 crops", "#2a78d6"),
    ("run3_triplet", "C: triplet, 640 crops", "#7d52c7"),
]
THREADS = 6
SEED = 6314
N_RANDOM_PAIRS = 200_000
OTHER_MOMENT_S = 1.0  # "another moment" of the right song: a segment starting more than 1 s away


# ---------- embedding ----------

def load_model(run):
    model = FingerprintEncoder()
    model.load_state_dict(torch.load(checkpoint_path(run), map_location="cpu", weights_only=False)["model"])
    return model.eval()


def cached_distractors(run, n_songs):
    """Test 2's distractor fingerprints for this run, one array per song."""
    out = []
    for c in range(0, n_songs, CHUNK):
        if run in ("run1", "run2"):
            data = dict(np.load(CACHE / f"chunk_{c // CHUNK:02d}.npz"))
            emb, counts = data[f"{run}_emb"], data[f"{run}_counts"]
        else:
            data = dict(np.load(CACHE / f"cnn_{run}" / f"chunk_{c // CHUNK:02d}.npz"))
            emb, counts = data["emb"], data["counts"]
        ends = np.cumsum(counts)
        out += [emb[a:b] for a, b in zip(ends - counts, ends)]
    return out[:n_songs]


def score_queries(query_emb, queries, val_emb, distractor_emb):
    """Per query: scores against the right song, its own segment, the best wrong song with 100 and
    2,100 songs, and the best other moment of the right song. A song's score is its best segment's."""
    embeddings = val_emb + distractor_emb
    counts = np.array([len(e) for e in embeddings])
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    index = np.concatenate(embeddings)
    song_of = np.repeat(np.arange(len(embeddings)), counts)
    n_val, n_val_segments = len(val_emb), int(counts[: len(val_emb)].sum())
    starts = np.concatenate([np.arange(c) * INDEX_HOP_S for c in counts])
    rows = []
    for a in range(0, len(query_emb), 200):
        sims = query_emb[a : a + 200] @ index.T
        song_scores = np.maximum.reduceat(sims, offsets, axis=1)
        best_100 = sims[:, :n_val_segments].argmax(axis=1)
        best_all = sims.argmax(axis=1)
        for i in range(len(sims)):
            q = queries.iloc[a + i]
            true = q["song"]
            seg = slice(offsets[true], offsets[true] + counts[true])
            seg_starts = starts[seg]
            own = int(np.abs(seg_starts - q["start_s"]).argmin())
            other = np.abs(seg_starts - q["start_s"]) > OTHER_MOMENT_S
            wrong = np.delete(song_scores[i], true)
            rows.append({
                "true_score": song_scores[i, true],
                "own_segment_score": sims[i, seg][own],
                "other_moment_score": sims[i, seg][other].max(),
                "best_wrong_100": wrong[: n_val - 1].max(),
                "best_wrong_2100": wrong.max(),
                "hit_100": bool(song_of[best_100[i]] == true),
                "hit_2100": bool(song_of[best_all[i]] == true),
            })
    return pd.DataFrame(rows)


def embed_run(run, val, val_audios, queries, query_features):
    torch.set_num_threads(THREADS)
    start = time.time()
    model = load_model(run)
    val_emb = embed_songs(model, val_audios)
    with torch.no_grad():
        query_emb = torch.cat([model(torch.from_numpy(query_features[s : s + 256]))
                               for s in range(0, len(query_features), 256)]).numpy()
    print(f"{run}: embedded in {time.time() - start:.0f} s", flush=True)

    distractor_emb = cached_distractors(run, 2000)
    scores = score_queries(query_emb, queries, val_emb, distractor_emb)
    per_query = pd.concat([queries[["query_id", "set", "excerpt_id", "track_id", "genre", "snr_db", "start_s"]],
                           scores], axis=1).assign(run=run)

    index_all = np.concatenate(val_emb + distractor_emb)
    song_all = np.repeat(np.arange(len(val_emb) + len(distractor_emb)), [len(e) for e in val_emb + distractor_emb])
    rng = np.random.default_rng(SEED)
    i, j = rng.integers(len(index_all), size=(2, 3 * N_RANDOM_PAIRS))
    keep = song_all[i] != song_all[j]
    i, j = i[keep][:N_RANDOM_PAIRS], j[keep][:N_RANDOM_PAIRS]
    random_pairs = np.sum(index_all[i] * index_all[j], axis=1)
    # Two moments of the same validation song, at least 2 s apart.
    same = []
    for e in val_emb:
        a, b = rng.integers(len(e), size=(2, 400))
        far = np.abs(a - b) * INDEX_HOP_S >= 2.0
        same.append(np.sum(e[a[far]] * e[b[far]], axis=1))
    val_index = np.concatenate(val_emb)
    eigen_all = np.sort(np.clip(np.linalg.eigvalsh(np.cov(index_all.T)), 0, None))[::-1]
    eigen_val = np.sort(np.clip(np.linalg.eigvalsh(np.cov(val_index.T)), 0, None))[::-1]
    norms = np.linalg.norm(np.concatenate([index_all, query_emb]), axis=1)

    OUT.mkdir(parents=True, exist_ok=True)
    per_query.to_csv(OUT / f"{run}_queries.csv", index=False)
    tmp = OUT / f"{run}.tmp.npz"
    np.savez(tmp, index_emb=val_index, index_song=np.repeat(np.arange(len(val_emb)), [len(e) for e in val_emb]),
             index_start=np.concatenate([np.arange(len(e)) * INDEX_HOP_S for e in val_emb]),
             query_emb=query_emb, random_pairs=random_pairs.astype(np.float32),
             same_song_pairs=np.concatenate(same).astype(np.float32), eigen_all=eigen_all, eigen_val=eigen_val,
             norm_max_error=np.abs(norms - 1).max())
    tmp.replace(OUT / f"{run}.npz")  # written last: marks the run as done
    print(f"{run}: done in {time.time() - start:.0f} s (largest |norm - 1|: {np.abs(norms - 1).max():.1e})", flush=True)


def check(run):
    """Hits and scores must match test 2 (results/distractors/) with 0 and 2,000 distractors."""
    mine = pd.read_csv(OUT / f"{run}_queries.csv")
    path = ROOT / "results" / "distractors" / ("queries.csv" if run in ("run1", "run2") else f"{run}/queries.csv")
    ref = pd.read_csv(path)
    ref = ref[ref["system"] == f"cnn_{run}"]
    for k, hit, wrong in [(0, "hit_100", "best_wrong_100"), (2000, "hit_2100", "best_wrong_2100")]:
        r = ref[ref["distractors"] == k].set_index(["set", "query_id"])
        m = mine.set_index(["set", "query_id"]).loc[r.index]
        print(f"  check {run}, {k} distractors: {int((m[hit] != r['hit']).sum())} hit mismatches of {len(r)}; "
              f"largest score difference {max((m['true_score'] - r['true_score']).abs().max(), (m[wrong] - r['best_wrong_score']).abs().max()):.1e}",
              flush=True)


def embed_all():
    todo = [run for run, _, _ in RUNS if not (OUT / f"{run}.npz").exists()]
    if todo:
        start = time.time()
        choose()  # the distractor table (exists; read only)
        val = pd.read_csv(ROOT / "splits" / "val.csv")
        val_audios = [load_audio(DATA_DIR / p) for p in val["path"]]
        queries = pd.concat([load_queries("val").assign(set="val"), load_queries("val_hard").assign(set="val_hard")],
                            ignore_index=True)
        queries["song"] = queries["track_id"].map({t: i for i, t in enumerate(val["track_id"])})
        features = np.empty((len(queries), 1, 256, 32), dtype=np.float32)
        for i in queries.sort_values(["path", "query_id"]).index:
            features[i, 0] = log_mel(load_query(queries.loc[i]))
        print(f"audio and query features ready in {time.time() - start:.0f} s", flush=True)
        for run in todo:
            embed_run(run, val, val_audios, queries, features)
    for run, _, _ in RUNS:
        check(run)


# ---------- figures ----------

def plot():
    from matplotlib.lines import Line2D

    from plots import GRID, TEXT_SECONDARY, plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    data = {run: dict(np.load(OUT / f"{run}.npz")) for run, _, _ in RUNS}
    queries = {run: pd.read_csv(OUT / f"{run}_queries.csv") for run, _, _ in RUNS}
    levels = [np.nan, 10, 5, 0, -5, -10]
    level_names = ["clean", "10", "5", "0", "-5", "-10"]  # column names (ASCII)
    tick_names = ["clean", "10", "5", "0", "−5", "−10"]

    def at(q, snr):
        return q[q["snr_db"].isna()] if np.isnan(snr) else q[q["snr_db"] == snr]

    def style(ax, title):
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")

    # Summary table
    rows = []
    for run, label, _ in RUNS:
        d, q = data[run], queries[run]
        eig_v, eig_a = d["eigen_val"], d["eigen_all"]
        row = {"run": run, "norm_max_error": float(d["norm_max_error"]),
               "random_pairs_mean": float(d["random_pairs"].mean()), "random_pairs_std": float(d["random_pairs"].std()),
               "random_pairs_p99": float(np.quantile(d["random_pairs"], 0.99)),
               "same_song_pairs_median": float(np.median(d["same_song_pairs"])),
               "effective_dims_val": float(eig_v.sum() ** 2 / (eig_v ** 2).sum()),
               "effective_dims_all": float(eig_a.sum() ** 2 / (eig_a ** 2).sum()),
               "pca2_share_val": float(eig_v[:2].sum() / eig_v.sum())}
        for snr, name in zip(levels, level_names):
            g = at(q, snr)
            for col in ["true_score", "own_segment_score", "other_moment_score", "best_wrong_100", "best_wrong_2100"]:
                row[f"{col}_median_{name}"] = float(g[col].median())
            row[f"recall_100_{name}"] = float(g["hit_100"].mean())
            row[f"recall_2100_{name}"] = float(g["hit_2100"].mean())
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    # 1. Similarity histograms at −10 dB, one panel per model, same axes (also a slide version)
    def histograms(name, figsize, title):
        bins = np.linspace(-0.3, 1.0, 66)
        fig, axes = plt.subplots(1, 4, figsize=figsize, sharex=True, sharey=True, layout="constrained")
        for ax, (run, label, color) in zip(axes, RUNS):
            d, q = data[run], at(queries[run], -10)
            ax.hist(d["random_pairs"], bins, density=True, color="#d9d8d3", label="two random segments, different songs")
            ax.hist(q["true_score"], bins, density=True, histtype="step", linewidth=2, color=color,
                    label="query → right song")
            ax.hist(q["best_wrong_100"], bins, density=True, histtype="step", linewidth=1.5, color="#0b0b0b",
                    linestyle=":", label="query → best wrong song, 100 songs")
            ax.hist(q["best_wrong_2100"], bins, density=True, histtype="step", linewidth=1.5, color="#0b0b0b",
                    linestyle="--", label="query → best wrong song, 2,100 songs")
            ax.text(0.02, 0.97, f"right song wins:\n{100 * q['hit_100'].mean():.0f}% (100 songs)\n"
                                f"{100 * q['hit_2100'].mean():.0f}% (2,100 songs)",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=TEXT_SECONDARY)
            ax.set_xlabel("Cosine similarity")
            style(ax, label)
        axes[0].set_ylabel("Density")
        handles, labels = axes[0].get_legend_handles_labels()
        handles[1] = Line2D([], [], color=TEXT_SECONDARY, linewidth=2)
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
        if title:
            fig.suptitle(title, x=0.01, ha="left")
        fig.savefig(FIGURES / name)
        plt.close(fig)

    histograms("similarity_histograms.png", (15, 4.2),
               "Queries at −10 dB: where the right song's score meets the best wrong song's")
    histograms("slide_similarity_histograms.png", (13, 4.6), None)

    val = pd.read_csv(ROOT / "splits" / "val.csv")
    rng = np.random.default_rng(SEED)
    picks = [int(rng.choice(np.flatnonzero(val["genre"] == g))) for g in sorted(val["genre"].unique())]
    palette = ["#2a78d6", "#eb6834", "#2e9e5b", "#c23b6e", "#8a6d1f", "#6b5ad6", "#1a9bb0", "#555452"]
    query_markers = [Line2D([], [], marker="o", linestyle="", markerfacecolor="none", color=TEXT_SECONDARY),
                     Line2D([], [], marker="X", linestyle="", color=TEXT_SECONDARY)]

    def draw_scores(ax, title):
        """Medians by noise level: right song, best wrong song with 100 and 2,100 songs."""
        x = np.arange(len(levels))
        for run, label, color in RUNS:
            s = summary[summary["run"] == run].iloc[0]
            ax.plot(x, [s[f"true_score_median_{n}"] for n in level_names], "-o", color=color, linewidth=2, label=label)
            ax.plot(x, [s[f"best_wrong_2100_median_{n}"] for n in level_names], "--", color=color, linewidth=1.5)
            ax.plot(x, [s[f"best_wrong_100_median_{n}"] for n in level_names], ":", color=color, linewidth=1.5)
        ax.set_xticks(x, tick_names)
        ax.set_xlabel("Signal-to-noise ratio (dB)")
        ax.set_ylabel("Median cosine similarity")
        style_handles = [Line2D([], [], color=TEXT_SECONDARY, linestyle=ls, linewidth=w) for ls, w in
                         [("-", 2), ("--", 1.5), (":", 1.5)]]
        first = ax.legend(frameon=False, loc="upper right", fontsize=8.5)
        ax.add_artist(first)
        ax.legend(style_handles, ["right song", "best wrong song, 2,100 songs", "best wrong song, 100 songs"],
                  frameon=False, loc="center left", fontsize=8.5)
        style(ax, title)

    def draw_songs(ax, run, title):
        """2-D PCA of the 8 songs' segments (dots) and their queries at 0 dB (o) and -10 dB (X)."""
        d, q = data[run], queries[run]
        segs = np.isin(d["index_song"], picks)
        mean = d["index_emb"][segs].mean(axis=0)
        _, sv, vt = np.linalg.svd(d["index_emb"][segs] - mean, full_matrices=False)
        share = (sv[:2] ** 2).sum() / (sv ** 2).sum()
        project = lambda e: (e - mean) @ vt[:2].T
        for colour, song in zip(palette, picks):
            p = project(d["index_emb"][d["index_song"] == song])
            ax.scatter(p[:, 0], p[:, 1], s=9, color=colour, alpha=0.55, linewidths=0)
            for snr, marker, size in [(0, "o", 34), (-10, "X", 46)]:
                rows = np.flatnonzero((q["track_id"] == val["track_id"][song]) & (q["snr_db"] == snr))
                p = project(d["query_emb"][rows])
                ax.scatter(p[:, 0], p[:, 1], s=size, marker=marker, facecolors="none" if marker == "o" else colour,
                           edgecolors=colour, linewidths=1.3)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        style(ax, title.format(share=100 * share))

    # 2. Medians by noise level
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    draw_scores(ax, "The right song's score falls with noise; the best wrong song's does not")
    fig.savefig(FIGURES / "scores_by_noise.png")
    plt.close(fig)

    # 3. PCA spectrum: how much of the 128 dimensions each model uses
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for run, label, color in RUNS:
        eig = data[run]["eigen_all"]
        share = eig / eig.sum()
        pr = eig.sum() ** 2 / (eig ** 2).sum()
        axes[0].plot(np.arange(1, 129), 100 * share, color=color, linewidth=2, label=f"{label} ({pr:.0f} dims)")
        axes[1].plot(np.arange(1, 129), 100 * np.cumsum(share), color=color, linewidth=2, label=label)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Variance explained (%)")
    axes[0].legend(frameon=False, fontsize=8.5, title="effective dimensions", title_fontsize=8.5)
    axes[1].set_ylabel("Cumulative variance explained (%)")
    axes[1].axhline(90, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    for ax, title in zip(axes, ["a. Variance per principal component", "b. Cumulative"]):
        ax.set_xlabel("Principal component (of 128)")
        ax.set_xlim(0, 129)
        style(ax, title)
    fig.suptitle("PCA of all 124,000 indexed segments (100 validation songs + 2,000 distractors)", x=0.01, ha="left")
    fig.savefig(FIGURES / "pca_spectrum.png")
    plt.close(fig)

    # 4. 2-D PCA of the same 8 songs (one per genre) for every model: an illustration only
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), layout="constrained")
    for ax, (run, label, _) in zip(axes.flat, RUNS):
        draw_songs(ax, run, label + ": 2 components keep {share:.0f}% of the variance")
    handles = [Line2D([], [], marker=".", linestyle="", color=c, markersize=9) for c in palette]
    fig.legend(handles + query_markers,
               [f"{val['genre'][s]} {val['track_id'][s]}" for s in picks] + ["query at 0 dB", "query at −10 dB"],
               loc="outside lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Same 8 songs (dots: their 1 s segments) and their queries, PCA fitted per model on these segments",
                 x=0.01, ha="left")
    fig.savefig(FIGURES / "pca_songs.png")
    plt.close(fig)

    # 5. For the deck: scores by noise level, and the 8 songs for model C
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.55, 1]})
    draw_scores(axes[0], "a. Median scores: the right song falls with noise")
    draw_songs(axes[1], "run3_triplet", "b. Model C, 8 songs, 2-D PCA ({share:.0f}% of variance)")
    axes[1].legend(query_markers + [Line2D([], [], marker=".", linestyle="", color=TEXT_SECONDARY, markersize=9)],
                   ["query at 0 dB", "query at −10 dB", "segments (colour = song)"],
                   frameon=False, loc="upper right", fontsize=8.5)
    fig.savefig(FIGURES / "slide_scores_and_songs.png")
    plt.close(fig)
    print(summary.T.to_string(), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["plot"]:
        embed_all()
    plot()
