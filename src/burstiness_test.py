"""Test 1 (hypothesis 3): does Shazam beat the CNN more often when the noise comes in bursts?

Burstiness of an excerpt's noise: the share of the 1 s noise piece's energy that lies in
its loudest quarter of 32 frames (8 of 32, 31.25 ms each). Steady noise gives about
0.25-0.4; a single short burst gives close to 1. The same noise piece is used at every
level of an excerpt, so burstiness is a property of the excerpt.

Secondary measure, per query: the clean share, i.e. the share of the 32 frames where the
music is louder than the noise once mixed at the query's level.

Prediction if hypothesis 3 holds: among queries where exactly one of tuned Shazam and
the CNN is right, Shazam's share is higher for the burstiest third of excerpts than for
the steadiest third (Fisher exact test on that 2x2 table). Primary comparison: tuned
Shazam against run 2 at -5/-10 dB. Queries of one excerpt share their noise, so they are
not fully independent: the p-values are somewhat optimistic.

    python src/burstiness_test.py   -> results/burstiness/, figures/discussion/burstiness_test.png
"""
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from queries import cached_audio, load_queries
from segment_selector import SAMPLE_RATE, mix_at_snr, rms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "burstiness"
FRAMES = 32
LOUDEST = 8
SYSTEMS = {"shazam": "Shazam (tuned)", "cnn_run1": "CNN run 1", "cnn_run2": "CNN run 2"}


def frame_energy(x):
    x = np.asarray(x[: SAMPLE_RATE], dtype=np.float64)
    return (x[: FRAMES * (len(x) // FRAMES)].reshape(FRAMES, -1) ** 2).sum(axis=1)


def burstiness(noise):
    e = np.sort(frame_energy(noise))[::-1]
    return e[:LOUDEST].sum() / e.sum()


def clean_share(music, noise, snr_db):
    scaled = mix_at_snr(music, noise, snr_db) - music  # the noise exactly as it was mixed
    return float((frame_energy(music) > frame_energy(scaled)).mean())


def fisher_two_sided(a, b, c, d):
    """Exact two-sided p for the 2x2 table [[a, b], [c, d]]."""
    n1, n2, k = a + b, c + d, a + c
    total = comb(n1 + n2, k)
    p = lambda x: comb(n1, x) * comb(n2, k - x) / total
    observed = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, k - n2), min(k, n1) + 1) if p(x) <= observed * (1 + 1e-9)))


def main():
    queries = pd.concat([load_queries("val").assign(set="val"), load_queries("val_hard").assign(set="val_hard")],
                        ignore_index=True)
    excerpts = queries.drop_duplicates("excerpt_id").set_index("excerpt_id")
    noise = {e: cached_audio(r["noise_path"])[round(r["noise_start_s"] * SAMPLE_RATE):][:SAMPLE_RATE]
             for e, r in excerpts.iterrows()}
    excerpts["burstiness"] = [burstiness(noise[e]) for e in excerpts.index]
    excerpts["third"] = pd.qcut(excerpts["burstiness"], 3, labels=["steady", "middle", "bursty"])

    noisy = queries[queries["snr_db"].notna()].copy()
    noisy["clean_share"] = [clean_share(cached_audio(r["path"])[round(r["start_s"] * SAMPLE_RATE):][:SAMPLE_RATE],
                                        noise[r["excerpt_id"]], r["snr_db"]) for _, r in noisy.sort_values("path").iterrows()]
    noisy = noisy.sort_index()
    for name in SYSTEMS:
        res = pd.concat([pd.read_csv(ROOT / "results" / f"{name}_val_queries.csv").assign(set="val"),
                         pd.read_csv(ROOT / "results" / f"{name}_val_hard_queries.csv").assign(set="val_hard")])
        noisy = noisy.merge(res[["set", "query_id", "hit"]].rename(columns={"hit": name}), on=["set", "query_id"])
    noisy = noisy.merge(excerpts[["burstiness", "third"]], left_on="excerpt_id", right_index=True)
    noisy["band"] = np.where(noisy["snr_db"] >= 0, "10/5/0 dB", "-5/-10 dB")

    rows = []
    for band, group in noisy.groupby("band"):
        for third, g in group.groupby("third", observed=True):
            row = {"band": band, "third": third, "queries": len(g),
                   "burstiness_median": g["burstiness"].median(), "clean_share_median": g["clean_share"].median()}
            row.update({f"recall_{n}": g[n].mean() for n in SYSTEMS})
            for cnn in ["cnn_run1", "cnn_run2"]:
                row[f"shazam_only_vs_{cnn}"] = int((g["shazam"] & ~g[cnn]).sum())
                row[f"{cnn}_only"] = int((~g["shazam"] & g[cnn]).sum())
            rows.append(row)
    table = pd.DataFrame(rows)
    tests = []
    for band, g in table.groupby("band"):
        steady, bursty = g.set_index("third").loc["steady"], g.set_index("third").loc["bursty"]
        for cnn in ["cnn_run1", "cnn_run2"]:
            a, b = bursty[f"shazam_only_vs_{cnn}"], bursty[f"{cnn}_only"]
            c, d = steady[f"shazam_only_vs_{cnn}"], steady[f"{cnn}_only"]
            tests.append({"band": band, "cnn": cnn, "bursty_shazam_share": a / (a + b), "steady_shazam_share": c / (c + d),
                          "bursty": f"{a}/{a + b}", "steady": f"{c}/{c + d}", "fisher_p": fisher_two_sided(a, b, c, d)})
    tests = pd.DataFrame(tests)

    # Same question with the secondary measure: thirds of queries by clean share, within each band.
    clean_rows = []
    for band, group in noisy.groupby("band"):
        group = group.assign(clean_third=pd.qcut(group["clean_share"].rank(method="first"), 3, labels=["least clean", "middle", "most clean"]))
        for third, g in group.groupby("clean_third", observed=True):
            a, b = int((g["shazam"] & ~g["cnn_run2"]).sum()), int((~g["shazam"] & g["cnn_run2"]).sum())
            clean_rows.append({"band": band, "third": third, "clean_share_median": g["clean_share"].median(),
                               "shazam_only": a, "cnn_run2_only": b, "shazam_share": a / (a + b) if a + b else np.nan,
                               **{f"recall_{n}": g[n].mean() for n in SYSTEMS}})
    clean_table = pd.DataFrame(clean_rows)

    OUT.mkdir(parents=True, exist_ok=True)
    excerpts[["noise_category", "burstiness", "third"]].to_csv(OUT / "excerpts.csv")
    noisy.to_csv(OUT / "queries.csv", index=False)
    table.to_csv(OUT / "by_third.csv", index=False)
    tests.to_csv(OUT / "tests.csv", index=False)
    clean_table.to_csv(OUT / "by_clean_share.csv", index=False)
    pd.set_option("display.width", 250)
    print(excerpts.groupby("third", observed=True)["burstiness"].describe()[["count", "min", "50%", "max"]].round(3))
    print(table.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    print(clean_table.round(3).to_string(index=False))
    return excerpts, noisy, table, tests, clean_table


def figure():
    """a. Recall@1 by burstiness third; b. share of the split decisions that Shazam wins."""
    from plots import BLUE, GRID, ORANGE, TEXT, TEXT_SECONDARY, plt
    table = pd.read_csv(OUT / "by_third.csv")
    tests = pd.read_csv(OUT / "tests.csv")
    colors = {"shazam": "#4d4c48", "cnn_run1": BLUE, "cnn_run2": ORANGE}
    thirds = ["steady", "middle", "bursty"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    ax = axes[0]
    for b, (band, offset) in enumerate([("10/5/0 dB", 0), ("-5/-10 dB", 4)]):
        g = table[table["band"] == band].set_index("third").loc[thirds]
        for i, name in enumerate(SYSTEMS):
            x = offset + np.arange(3) + (i - 1) * 0.27
            ax.bar(x, 100 * g[f"recall_{name}"], 0.25, color=colors[name], label=SYSTEMS[name] if b == 0 else None)
            for xi, v in zip(x, g[f"recall_{name}"]):
                ax.text(xi, 2, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=7, color="white", rotation=90)
    ax.set_xticks([0, 1, 2, 4, 5, 6], [f"{t}\n" + ("10/5/0 dB" if i < 3 else "−5/−10 dB") if i in (1, 4) else t
                                       for i, t in enumerate(thirds * 2)], fontsize=9)
    ax.set_xticks([0, 1, 2, 4, 5, 6], ["steady", "middle\n10, 5, 0 dB", "bursty", "steady", "middle\n−5, −10 dB", "bursty"],
                  fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Recall@1 (%)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=3)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("a. Bursty noise helps every system (thirds of the 500 excerpts)", loc="left")

    ax = axes[1]
    for i, (band, label) in enumerate([("-5/-10 dB", "−5, −10 dB"), ("10/5/0 dB", "10, 5, 0 dB")]):
        for j, cnn in enumerate(["cnn_run2", "cnn_run1"]):
            t = tests[(tests["band"] == band) & (tests["cnn"] == cnn)].iloc[0]
            y = i * 2.6 + j
            for value, text, dx, color in ((t["steady_shazam_share"], t["steady"], -0.18, "#b5b3ad"),
                                           (t["bursty_shazam_share"], t["bursty"], 0.18, colors["shazam"])):
                ax.barh(y + dx, 100 * value, 0.34, color=color)
                ax.text(100 * value + 1, y + dx, f"{100 * value:.0f}% ({text})", va="center", fontsize=8.5, color=TEXT,
                        bbox=dict(fc="white", ec="none", pad=0.6))
            ax.text(99, y, f"p = {t['fisher_p']:.2f}", va="center", ha="right", fontsize=8.5, color=TEXT_SECONDARY)
    ax.axvline(50, color=TEXT, linestyle="--", linewidth=1, zorder=0)
    ax.set_yticks([0, 1, 2.6, 3.6], ["vs. run 2, −5/−10 dB", "vs. run 1, −5/−10 dB", "vs. run 2, 10/5/0 dB", "vs. run 1, 10/5/0 dB"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Split decisions won by Shazam (%): grey steadiest third, dark burstiest third")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("b. Shazam does not gain more from bursts than the CNN", loc="left")
    out = ROOT / "figures" / "discussion"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "burstiness_test.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
    figure()
