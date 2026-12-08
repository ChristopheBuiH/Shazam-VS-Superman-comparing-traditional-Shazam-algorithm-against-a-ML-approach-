"""Run one identification system on a query set and measure it.

    python src/evaluate.py shazam val
    python src/evaluate.py cnn val run1      # the neural fingerprint, best checkpoint of a run
    python src/evaluate.py cnn val run1 6    # same, with 6 CPU threads instead of 1
    python src/evaluate.py shazam_untuned val  # Shazam with its initial peak box (before tuning)
    python src/evaluate.py shazam val_hard   # the harder queries (-5 and -10 dB), same songs indexed

Protocol:
  - The index holds the clean, whole songs of the split (validation: the 100
    validation songs). Nothing else is indexed.
  - Each query (queries/<split>.csv, see queries.py) is answered on its own.
    The system ranks every indexed song; a top score of 0 means no answer.
  - Hit (recall@1): the right song is ranked first. Position hit: also, the
    estimated start is within POSITION_TOLERANCE_S of the true start.
  - Rates are given per SNR level with a 95% Wilson interval.
  - Latency: wall-clock time per query from audio to ranking (decoding the MP3
    and mixing the noise are not counted), measured on the same queries in the
    same pass, one query at a time, after WARM_UP queries; memory: size of the index.

Writes results/<system>_<split>_queries.csv (one row per query),
results/<system>_<split>_summary.csv (one row per SNR level) and
results/<system>_<split>_system.csv (index size, build time, settings), and
draws the figures in figures/<system>/. For the CNN, <system> is cnn_<run>
(cnn_<run>_t<threads> with more than one thread).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from queries import cached_audio, load_queries, load_query

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
POSITION_TOLERANCE_S = 0.5
WARM_UP = 5
Z = 1.96  # 95% interval


def snr_label(snr_db):
    return "clean" if np.isnan(snr_db) else f"{snr_db:g} dB"


def wilson(hits, n):
    """95% Wilson interval of a proportion (stays inside [0, 1] near 0% and 100%)."""
    p = hits / n
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return centre - half, centre + half


# Shazam's initial peak box, before the validation sweep froze ±2 x ±4 (2026-12-06).
UNTUNED = {"PEAK_TIME_RADIUS": 5, "PEAK_FREQ_RADIUS": 8}


def build_system(name, split, run="run1", threads=1):
    songs = pd.read_csv(ROOT / "splits" / f"{split.removesuffix('_hard')}.csv")  # val_hard: the val songs
    audios = [cached_audio(path) for path in songs["path"]]
    start = time.perf_counter()
    if name in ("shazam", "shazam_untuned"):
        import shazam
        if name == "shazam_untuned":
            for key, value in UNTUNED.items():
                setattr(shazam, key, value)
        system = shazam.ShazamIndex(songs["track_id"], audios)
        if name == "shazam_untuned":
            system.name = "Shazam (untuned)"
        settings = {key: getattr(shazam, key) for key in shazam.PARAMETERS}
    elif name == "cnn":
        from cnn_index import CnnIndex
        system = CnnIndex(songs["track_id"], audios, run=run, threads=threads)
        settings = system.settings
    else:
        raise SystemExit(f"unknown system {name}")
    build_s = time.perf_counter() - start
    info = {"songs": len(songs), "audio_s": sum(len(a) for a in audios) / 8000, "build_s": build_s,
            "memory_bytes": system.memory_bytes, **settings}
    if hasattr(system, "peaks_per_s"):
        info.update(peaks_per_s=float(np.mean(system.peaks_per_s)), hashes_per_s=float(np.mean(system.hashes_per_s)))
    return system, info


def run(system, queries):
    rows = []
    order = queries.sort_values(["path", "query_id"]).index  # keeps each song's audio in the cache
    for count, i in enumerate(np.concatenate([order[:WARM_UP], order])):
        query = queries.loc[i]
        result = system.identify(load_query(query))
        if count < WARM_UP:
            continue
        ranking, scores = result["ranking"], result["scores"]
        # Shazam: a score of 0 (no matching hash) is no answer. The CNN always answers.
        floor = getattr(system, "no_answer_score", 0)
        answered = scores[0] > floor
        true_at = np.flatnonzero(ranking == query["track_id"])[0]
        found = scores[true_at] > floor
        predicted = ranking[0] if answered else -1
        rows.append({
            "query_id": query["query_id"], "excerpt_id": query["excerpt_id"], "track_id": query["track_id"],
            "genre": query["genre"], "snr_db": query["snr_db"], "noise_category": query["noise_category"],
            "true_start_s": query["start_s"], "predicted": predicted, "hit": predicted == query["track_id"],
            "position_hit": predicted == query["track_id"]
            and abs(result["start_s"][0] - query["start_s"]) <= POSITION_TOLERANCE_S,
            "estimated_start_s": result["start_s"][0] if answered else np.nan,
            "rank_of_true": true_at + 1 if found else np.nan,
            "true_score": scores[true_at], "best_wrong_score": scores[0] if not predicted == query["track_id"]
            else (scores[1] if len(scores) > 1 else 0),
            "n_peaks": result.get("n_peaks", np.nan), "n_hashes": result.get("n_hashes", np.nan),
            "n_matches": result.get("n_matches", np.nan),
            "time_front_end_s": result["time_front_end_s"], "time_fingerprint_s": result["time_fingerprint_s"],
            "time_search_s": result["time_search_s"],
        })
    results = pd.DataFrame(rows).sort_values("query_id", ignore_index=True)
    results["time_total_s"] = results[["time_front_end_s", "time_fingerprint_s", "time_search_s"]].sum(axis=1)
    return results


def summarize(results):
    rows = []
    for snr_db, group in results.groupby(results["snr_db"].fillna(np.inf), sort=False):
        snr_db = np.nan if np.isinf(snr_db) else snr_db
        n, hits, positions = len(group), int(group["hit"].sum()), int(group["position_hit"].sum())
        rows.append({
            "snr": snr_label(snr_db), "snr_db": snr_db, "queries": n,
            "recall_at_1": hits / n, "recall_low": wilson(hits, n)[0], "recall_high": wilson(hits, n)[1],
            "position_accuracy": positions / n, "position_low": wilson(positions, n)[0],
            "position_high": wilson(positions, n)[1],
            "recall_at_5": float((group["rank_of_true"] <= 5).mean()),
            "no_answer": float((group["predicted"] == -1).mean()),
            "latency_median_ms": 1000 * group["time_total_s"].median(),
            "latency_p95_ms": 1000 * group["time_total_s"].quantile(0.95),
            "hashes_per_query": group["n_hashes"].mean(),
        })
    return pd.DataFrame(rows)


def main(name="shazam", split="val", checkpoint="run1", threads="1"):
    if split.startswith("eval"):
        raise SystemExit("the evaluation songs are for the final run only")
    threads = int(threads)
    system, info = build_system(name, split, checkpoint, threads)
    if name == "cnn":
        name = f"cnn_{checkpoint}" + (f"_t{threads}" if threads > 1 else "")
    print(f"{system.name} index of {info['songs']} {split} songs: {info['memory_bytes'] / 1e6:.2f} MB, "
          f"built in {info['build_s']:.1f} s")
    queries = load_queries(split)
    results = run(system, queries)
    summary = summarize(results)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / f"{name}_{split}_queries.csv", index=False)
    summary.to_csv(RESULTS_DIR / f"{name}_{split}_summary.csv", index=False)
    pd.Series(info).to_csv(RESULTS_DIR / f"{name}_{split}_system.csv", header=["value"])
    print(summary.round(3).to_string(index=False))

    import plots_identification as figures
    out_dir = ROOT / "figures" / name
    figures.identification_results(results, summary, info, system.name, out_dir, split,
                                   getattr(system, "stage_names", None), getattr(system, "score_kind", "matches"))
    figures.protocol_diagram(ROOT / "figures" / "evaluation_protocol_val.png")
    song = queries[queries["track_id"] == queries["track_id"].iloc[0]]
    first = song[song["excerpt_id"] == song["excerpt_id"].iloc[0]]
    figures.query_set_figure(song, cached_audio(song["path"].iloc[0]), [load_query(row) for _, row in first.iterrows()],
                             ROOT / "figures" / f"query_set_{split}.png")
    if name == "shazam" and split == "val":  # the example is a 5 dB query
        # A typical noisy query followed through every step: at 5 dB, answered
        # correctly, with the median score of the correct answers at that level.
        correct = results[(results["snr_db"] == 5.0) & results["hit"]]
        typical = correct.iloc[(correct["true_score"] - correct["true_score"].median()).abs().argmin()]
        example = queries.set_index("query_id").loc[typical["query_id"]]
        figures.shazam_pipeline(system, cached_audio(example["path"]), example["track_id"], load_query(example),
                                example["start_s"], "5 dB", out_dir / "pipeline_steps.png")
    return system, results, summary


if __name__ == "__main__":
    main(*sys.argv[1:])
