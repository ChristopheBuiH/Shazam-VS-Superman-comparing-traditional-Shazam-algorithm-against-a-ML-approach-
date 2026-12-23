"""The final test (protocol frozen 2026-12-11, decisions_handout.md section 7): run once.

Index: the 200 evaluation songs only. Queries: 5 one-second excerpts per song, each with one
piece of test noise (ESC-50 fold 5), at clean, 10, 5, 0, -5 and -10 dB: queries/eval.csv (clean
to 0 dB) and queries/eval_hard.csv (-5, -10 dB), built by queries.py's recipe exactly as for
validation. Systems, all frozen: CNN A (run3, the main model), C (run3_triplet), run 1, run 2,
tuned Shazam (the main baseline) and untuned Shazam. Each system is built and run alone, one CPU
thread, so its latency is measured as on validation (evaluate.py's run()). Main comparison: A vs.
tuned Shazam, recall@1 at each level, exact McNemar test on paired queries.

    python src/final_test.py dry     the same pipeline on the validation songs and queries, into
                                     results/final_test_dryrun/ (nothing else is written); checks that
                                     every system reproduces its validation results query by query
    python src/final_test.py run     THE TEST: builds the evaluation queries (once), then runs every
                                     system not done yet -> results/final_test/
    python src/final_test.py report  tables, paired tests and figures from results/final_test/
                                     -> results/final_test/*.csv, figures/final_test/*.png

A system's files are written at the end of its run (summary last), so an interrupted run resumes
at the next system. Launch the real run from Explorer (start_final_test.bat), with nothing else
running on the machine: latency is measured in the same pass.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate
import queries as query_sets

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = [  # name in the files, label, colour, line style, evaluate.build_system arguments
    ("cnn_run3", "CNN A: NT-Xent, 640 crops (main)", "#2a78d6", "-", ("cnn", "run3")),
    ("cnn_run3_triplet", "CNN C: triplet, 640 crops", "#7d52c7", "-", ("cnn", "run3_triplet")),
    ("cnn_run1", "CNN run 1", "#8a8984", "--", ("cnn", "run1")),
    ("cnn_run2", "CNN run 2", "#eb6834", "-", ("cnn", "run2")),
    ("shazam", "Shazam (tuned)", "#4d4c48", "-", ("shazam", None)),
    ("shazam_untuned", "Shazam (untuned)", "#b5b4ae", ":", ("shazam_untuned", None)),
]
MAIN = ("cnn_run3", "shazam")
LEVELS = [np.nan, 10.0, 5.0, 0.0, -5.0, -10.0]
LEVEL_NAMES = ["clean", "10", "5", "0", "−5", "−10"]


def query_table(split):
    """The 6,000 (eval) or 3,000 (val) queries: <split>.csv and <split>_hard.csv, one table."""
    if split == "eval" and not (query_sets.QUERIES_DIR / "eval.csv").exists():
        print("building the evaluation queries (once): queries/eval.csv, queries/eval_hard.csv", flush=True)
    table = pd.concat([query_sets.load_queries(split).assign(set=split),
                       query_sets.load_queries(f"{split}_hard").assign(set=f"{split}_hard")], ignore_index=True)
    table["query_id"] = np.where(table["set"] == split, table["query_id"], table["query_id"] + 100_000)
    return table


def run_system(name, args, split, out):
    import shazam
    saved = {key: getattr(shazam, key) for key in shazam.PARAMETERS}  # untuned Shazam changes them
    kind, checkpoint = args
    try:
        start = time.time()
        system, info = evaluate.build_system(kind, split, checkpoint or "run1", threads=1)
        print(f"{name}: index of {info['songs']} songs, {info['memory_bytes'] / 1e6:.2f} MB, "
              f"built in {info['build_s']:.0f} s", flush=True)
        results = evaluate.run(system, query_table(split))
    finally:
        for key, value in saved.items():
            setattr(shazam, key, value)
    summary = evaluate.summarize(results)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / f"{name}_queries.csv", index=False)
    pd.Series(info).to_csv(out / f"{name}_system.csv", header=["value"])
    summary.to_csv(out / f"{name}_summary.csv", index=False)  # last: marks the system as done
    print(f"{name}: done in {(time.time() - start) / 60:.1f} min; recall@1 "
          + " / ".join(f"{r:.3f}" for r in summary["recall_at_1"]), flush=True)


def run_all(split, out):
    print(f"{split}: {len(query_table(split))} queries; results -> {out.relative_to(ROOT)}", flush=True)
    for name, _, _, _, args in SYSTEMS:
        if (out / f"{name}_summary.csv").exists():
            print(f"{name}: already done, skipped", flush=True)
            continue
        run_system(name, args, split, out)


def dry_run():
    """The whole pipeline on validation, then a query-by-query comparison with the validation results."""
    out = ROOT / "results" / "final_test_dryrun"
    run_all("val", out)
    for name, *_ in SYSTEMS:
        mine = pd.read_csv(out / f"{name}_queries.csv")
        ref = pd.concat([pd.read_csv(ROOT / "results" / f"{name}_val_queries.csv"),
                         pd.read_csv(ROOT / "results" / f"{name}_val_hard_queries.csv")
                         .assign(query_id=lambda d: d["query_id"] + 100_000)])
        m, r = mine.set_index("query_id").sort_index(), ref.set_index("query_id").sort_index()
        assert (m.index == r.index).all(), name
        print(f"check {name}: {int((m['hit'] != r['hit']).sum())} hit and "
              f"{int((m['position_hit'] != r['position_hit']).sum())} position differences of {len(m)}; "
              f"largest score difference {float((m['true_score'] - r['true_score']).abs().max()):.1e}", flush=True)
    report(out, ROOT / "figures" / "final_test_dryrun", "validation dry run")


# ---------- report ----------

def mcnemar(a, b):
    """Exact two-sided McNemar test on paired hits: (only a right, only b right, p)."""
    from scipy.stats import binomtest
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


def level_of(values):
    return [("clean" if np.isnan(v) else f"{v:g} dB") for v in values]


def report(out, figures, title):
    from plots import GRID, TEXT_SECONDARY, plt
    from plots_identification import _esc50_group

    figures.mkdir(parents=True, exist_ok=True)
    per_query = {name: pd.read_csv(out / f"{name}_queries.csv").set_index("query_id").sort_index()
                 for name, *_ in SYSTEMS}
    systems = {name: pd.read_csv(out / f"{name}_system.csv", index_col=0)["value"] for name, *_ in SYSTEMS}

    # One table: every system x level
    rows = []
    for name, label, *_ in SYSTEMS:
        s = pd.read_csv(out / f"{name}_summary.csv")
        s.insert(0, "system", name)
        rows.append(s)
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(out / "all_systems_by_level.csv", index=False)

    # Paired tests: the main comparison first, then every pair, per level and for recall@1 and position
    tests = []
    names = [n for n, *_ in SYSTEMS]
    pairs = [MAIN] + [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if (a, b) != MAIN]
    for a, b in pairs:
        qa, qb = per_query[a], per_query[b]
        for level in LEVELS:
            mask = qa["snr_db"].isna() if np.isnan(level) else qa["snr_db"] == level
            for metric in ("hit", "position_hit"):
                only_a, only_b, p = mcnemar(qa.loc[mask, metric].astype(bool), qb.loc[mask, metric].astype(bool))
                tests.append({"a": a, "b": b, "main": (a, b) == MAIN, "level": level_of([level])[0],
                              "metric": "recall_at_1" if metric == "hit" else "position_accuracy",
                              "a_rate": qa.loc[mask, metric].mean(), "b_rate": qb.loc[mask, metric].mean(),
                              "only_a": only_a, "only_b": only_b, "p": p})
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "paired_tests.csv", index=False)

    x = np.arange(len(LEVELS))

    def by_level(ax, column, low, high, ylabel, panel_title):
        for name, label, color, line, _ in SYSTEMS:
            s = table[table["system"] == name].set_index("snr").loc[level_of(LEVELS)]
            ax.plot(x, 100 * s[column], line, color=color, marker="o", linewidth=2.2 if name in MAIN else 1.6,
                    label=label)
            ax.fill_between(x, 100 * s[low], 100 * s[high], color=color, alpha=0.10, linewidth=0)
        ax.set_xticks(x, LEVEL_NAMES)
        ax.set_xlabel("Signal-to-noise ratio (dB)")
        ax.set_ylabel(ylabel)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(panel_title, loc="left")

    # 1. Recall@1 and position accuracy by level, all six systems, with 95% intervals
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    by_level(axes[0], "recall_at_1", "recall_low", "recall_high", "Recall@1 (%)", "a. Recall@1 (right song)")
    by_level(axes[1], "position_accuracy", "position_low", "position_high", "Position accuracy (%)",
             "b. Position accuracy (right song, start within ±0.5 s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    per_level = int(table["queries"].iloc[0])
    fig.suptitle(f"{title}: all six systems, {per_level:,} queries per level (shaded: 95% intervals)", x=0.01, ha="left")
    fig.savefig(figures / "recall_position_by_level.png")
    plt.close(fig)

    # 2. Main comparison: A vs tuned Shazam, recall@1 per level with the paired test
    main = tests[tests["main"] & (tests["metric"] == "recall_at_1")].set_index("level").loc[level_of(LEVELS)]
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    width = 0.38
    for offset, (name, rate) in zip([-width / 2, width / 2], [(MAIN[0], "a_rate"), (MAIN[1], "b_rate")]):
        label, color = next((l, c) for n, l, c, *_ in SYSTEMS if n == name)
        bars = ax.bar(x + offset, 100 * main[rate], width, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    for i, (_, r) in enumerate(main.iterrows()):
        stars = "p < 0.001" if r["p"] < 0.001 else f"p = {r['p']:.3f}"
        ax.text(i, 3, f"{r['only_a']} vs {r['only_b']}\n{stars}", ha="center", fontsize=8, color="white")
    ax.set_xticks(x, LEVEL_NAMES)
    ax.set_xlabel("Signal-to-noise ratio (dB)")
    ax.set_ylabel("Recall@1 (%)")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, loc="upper right", fontsize=9, ncol=2)
    ax.grid(color=GRID, linewidth=0.8, axis="y")
    ax.set_axisbelow(True)
    ax.set_title(f"{title}, main comparison (in the bars: queries only A / only Shazam got right; exact McNemar)",
                 loc="left", fontsize=10)
    fig.savefig(figures / "main_comparison.png")
    plt.close(fig)

    # 3. Cost: index memory per hour of audio and median latency per query
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    labels = [l for _, l, *_ in SYSTEMS]
    colors = [c for _, _, c, *_ in SYSTEMS]
    hours = [float(systems[n]["audio_s"]) / 3600 for n, *_ in SYSTEMS]
    memory = [float(systems[n]["memory_bytes"]) / 1e6 / h for (n, *_), h in zip(SYSTEMS, hours)]
    latency = [per_query[n]["time_total_s"].median() * 1000 for n, *_ in SYSTEMS]
    p95 = [per_query[n]["time_total_s"].quantile(0.95) * 1000 for n, *_ in SYSTEMS]
    y = np.arange(len(SYSTEMS))[::-1]
    for ax, values, xlabel, panel in [(axes[0], memory, "Index memory (MB per hour of audio)", "a. Index memory"),
                                      (axes[1], latency, "Median time per query (ms, 1 CPU thread)",
                                       "b. Latency (line: 95th percentile)")]:
        ax.barh(y, values, color=colors)
        ax.set_yticks(y, labels)
        ax.set_xlabel(xlabel)
        ax.grid(color=GRID, linewidth=0.8, axis="x")
        ax.set_axisbelow(True)
        ax.set_title(panel, loc="left")
    axes[1].hlines(y, latency, p95, color=TEXT_SECONDARY, linewidth=1.2)
    for ax, values, ends in [(axes[0], memory, memory), (axes[1], latency, p95)]:
        for yi, value, end in zip(y, values, ends):  # the value, written past the bar or its p95 line
            ax.text(end + 0.01 * max(ends), yi, f"{value:.1f}", va="center", fontsize=8.5)
        ax.set_xlim(0, 1.12 * max(ends))
    axes[0].text(0.98, 0.02, "CNNs also carry 58.7 MB of weights", transform=axes[0].transAxes, ha="right",
                 fontsize=8.5, color=TEXT_SECONDARY)
    fig.suptitle(f"{title}: cost of each system", x=0.01, ha="left")
    fig.savefig(figures / "memory_latency.png")
    plt.close(fig)

    # 4. Recall@1 by noise group at -5/-10 dB and at 10/5/0 dB
    group_of = _esc50_group(None)
    groups = ["Animals", "Natural soundscapes", "Human, non-speech", "Domestic", "Urban"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), layout="constrained", sharey=True)
    width = 0.8 / len(SYSTEMS)
    for ax, (panel, levels) in zip(axes, [("a. Noise at 10, 5 and 0 dB", [10, 5, 0]),
                                          ("b. Noise at −5 and −10 dB", [-5, -10])]):
        for k, (name, label, color, *_) in enumerate(SYSTEMS):
            q = per_query[name]
            q = q[q["snr_db"].isin(levels)]
            rate = q.groupby(q["noise_category"].map(group_of))["hit"].mean().reindex(groups)
            ax.bar(np.arange(len(groups)) + (k - (len(SYSTEMS) - 1) / 2) * width, 100 * rate, width, color=color,
                   label=label)
        ax.set_xticks(np.arange(len(groups)), [g.replace(" ", "\n", 1) for g in groups], fontsize=9)
        ax.grid(color=GRID, linewidth=0.8, axis="y")
        ax.set_axisbelow(True)
        ax.set_title(panel, loc="left")
    axes[0].set_ylabel("Recall@1 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"{title}: recall@1 by ESC-50 noise group", x=0.01, ha="left")
    fig.savefig(figures / "recall_by_noise_group.png")
    plt.close(fig)

    show = table.assign(r1=lambda d: (100 * d["recall_at_1"]).round(1), pos=lambda d: (100 * d["position_accuracy"]).round(1))
    print(show.pivot(index="system", columns="snr", values="r1")[level_of(LEVELS)].to_string(), flush=True)
    print(main[["a_rate", "b_rate", "only_a", "only_b", "p"]].round(4).to_string(), flush=True)
    print(f"figures -> {figures.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "dry":
        dry_run()
    elif command == "run":
        run_all("eval", ROOT / "results" / "final_test")
        report(ROOT / "results" / "final_test", ROOT / "figures" / "final_test", "Final test")
    elif command == "report":
        report(ROOT / "results" / "final_test", ROOT / "figures" / "final_test", "Final test")
    else:
        raise SystemExit(__doc__)
