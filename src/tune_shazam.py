"""Shazam parameter sweep on the validation queries (never on the evaluation songs).

Procedure (approved 2026-12-05): change one parameter group at a time, starting
from the current values in shazam.py, rerun the same 2,000 validation queries,
and compare recall@1 at 5 and 0 dB with index size and latency. Then one more
configuration combining each group's best values (best = highest mean recall@1
at 5 and 0 dB). The values in shazam.py are not changed here: what to freeze
is decided afterwards.

    python src/tune_shazam.py           -> results/shazam_tuning/tuning.csv
                                       (configurations already in the file are skipped)
"""
import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate
import queries as query_module
import shazam

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "shazam_tuning" / "tuning.csv"

GROUPS = {
    "peaks": {"PEAK_TIME_RADIUS": [1, 2, 3, 4, 5, 7], "PEAK_FREQ_RADIUS": [2, 3, 4, 6, 8, 12, 16]},  # 1 and 2-3: added, best was on the edge
    "range": {"PEAK_RANGE_DB": [30.0, 40.0, 50.0, 60.0, 80.0]},
    "pairs": {"FAN_OUT": [5, 10, 20, 30], "TARGET_MAX_DT": [10, 20, 31], "TARGET_MAX_DF": [16, 32, 64, 255]},
    "offset": {"OFFSET_TOLERANCE": [0, 1, 2, 3]},
}
# The sweep started from the initial values (before the peak box was frozen at ±2 x ±4).
DEFAULTS = {**shazam.PARAMETERS, "PEAK_TIME_RADIUS": 5, "PEAK_FREQ_RADIUS": 8}
SELECTION_SNRS = (5.0, 0.0)


def label(params):
    return " ".join(f"{k}={v:g}" for k, v in params.items() if v != DEFAULTS[k]) or "defaults"


def measure(params, audios, songs, table):
    params = {k: type(DEFAULTS[k])(v) for k, v in params.items()}  # ints stay ints (used as sizes)
    for k, v in {**DEFAULTS, **params}.items():
        setattr(shazam, k, v)
    index = shazam.ShazamIndex(songs["track_id"], audios)
    results = evaluate.run(index, table)
    summary = evaluate.summarize(results).set_index("snr")
    row = {**DEFAULTS, **params}
    for snr in summary.index:
        row[f"recall1_{snr}"] = summary.loc[snr, "recall_at_1"]
        row[f"position_{snr}"] = summary.loc[snr, "position_accuracy"]
        row[f"recall5_{snr}"] = summary.loc[snr, "recall_at_5"]
    row["selection"] = float(np.mean([results.loc[results["snr_db"] == s, "hit"].mean() for s in SELECTION_SNRS]))
    hours = sum(len(a) for a in audios) / shazam.SAMPLE_RATE / 3600
    row.update(index_mb=index.memory_bytes / 1e6, mb_per_hour=index.memory_bytes / 1e6 / hours,
               peaks_per_s=float(np.mean(index.peaks_per_s)), hashes_per_s=float(np.mean(index.hashes_per_s)),
               hashes_per_query=results["n_hashes"].mean(),
               latency_median_ms=1000 * results["time_total_s"].median(),
               latency_p95_ms=1000 * results["time_total_s"].quantile(0.95))
    return row


def main():
    # Keep every song and noise clip in memory: the sweep reloads them for each configuration.
    big_cache = lru_cache(maxsize=None)(query_module.cached_audio.__wrapped__)
    query_module.cached_audio = evaluate.cached_audio = big_cache
    songs = pd.read_csv(ROOT / "splits" / "val.csv")
    audios = [big_cache(path) for path in songs["path"]]
    table = query_module.load_queries("val")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["group", "config"])

    def run(group, params):
        nonlocal done
        name = label(params)
        if ((done["group"] == group) & (done["config"] == name)).any():
            return
        row = {"group": group, "config": name, **measure(params, audios, songs, table)}
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(OUT, index=False)
        print(f"{group:7s} {name:60s} recall@1 10/5/0 dB {row['recall1_10 dB']:.3f} {row['recall1_5 dB']:.3f} "
              f"{row['recall1_0 dB']:.3f}  index {row['index_mb']:.1f} MB  {row['latency_median_ms']:.2f} ms",
              flush=True)

    run("baseline", {})
    for group, grid in GROUPS.items():
        for values in itertools.product(*grid.values()):
            run(group, dict(zip(grid, values)))

    best = {}
    for group, grid in GROUPS.items():
        rows = done[done["group"] == group]
        top = rows.loc[rows["selection"].idxmax()]
        best.update({k: top[k] for k in grid})
    run("combined", best)


if __name__ == "__main__":
    main()
