"""How a query's noise is mixed, for the deck (added 2026-12-11; reads audio only, writes one figure).

One validation excerpt is mixed at 0 dB with two pieces of validation noise (ESC-50 fold 4): the
burstiest dog piece and the steadiest rain piece among the 0 dB validation queries. The music is
the excerpt of the dog query; with rain it is an illustration (that pairing is not a validation
query). Mixing is exactly as in queries.py: noisy = clean + g * noise, with g set so that the RMS
ratio over the whole second gives the SNR (segment_selector.mix_at_snr).

    python src/plots_noise_mixing.py  ->  figures/noise_mixing/noise_mixing.png
"""
from pathlib import Path

import numpy as np
import pandas as pd

from features import SAMPLE_RATE, log_mel
from plots import GRID, ORANGE, SEQUENTIAL, _frequency_axis, plt
from queries import load_queries
from segment_selector import DATA_DIR, load_audio, mix_at_snr, rms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "noise_mixing"
SNR_DB = 0.0
FRAME = 256  # 32 ms, as the front end's hop


def piece(path, start_s):
    audio = load_audio(DATA_DIR / path)
    start = round(start_s * SAMPLE_RATE)
    return audio[start : start + SAMPLE_RATE]


def loudest_quarter_share(noise):
    """Share of the piece's energy in its loudest quarter of frames (as burstiness_test.py)."""
    energy = np.sort((noise[: len(noise) // FRAME * FRAME].reshape(-1, FRAME) ** 2).sum(axis=1))[::-1]
    return energy[: len(energy) // 4].sum() / energy.sum()


def main():
    queries = load_queries("val")
    queries = queries[queries["snr_db"] == SNR_DB]
    picked = {}
    for category, pick in [("dog", np.argmax), ("rain", np.argmin)]:
        rows = queries[queries["noise_category"] == category]
        shares = [loudest_quarter_share(piece(r.noise_path, r.noise_start_s)) for r in rows.itertuples()]
        best = int(pick(shares))
        picked[category] = (rows.iloc[best], float(shares[best]))
    dog = picked["dog"][0]
    clean = piece(dog["path"], dog["start_s"])
    t = np.arange(len(clean)) / SAMPLE_RATE

    fig, axes = plt.subplots(2, 2, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]})
    axes[1, 0].sharey(axes[0, 0])  # same music, same scale in both rows
    music = f"{dog['genre']} {dog['track_id']}"
    for row, (category, label) in enumerate([("dog", f"Dog bark + {music}"),
                                              ("rain", f"Rain + the same music (illustration)")]):
        recipe, share = picked[category]
        noise = piece(recipe["noise_path"], recipe["noise_start_s"])
        gain = rms(clean) / (rms(noise) * 10 ** (SNR_DB / 20))
        mixed = mix_at_snr(clean, noise, SNR_DB)
        ax = axes[row, 0]
        ax.plot(t, clean, color="#8a8984", linewidth=0.6, label="clean music")
        ax.plot(t, gain * noise, color=ORANGE, linewidth=0.6, alpha=0.85, label="noise after scaling")
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_title(f"{label}, {SNR_DB:g} dB: the noise's loudest quarter holds {100 * share:.0f}% of its energy",
                     loc="left")
        if row == 0:
            ax.legend(frameon=False, loc="upper right", fontsize=8.5, ncol=2)
        else:
            ax.set_xlabel("Time (s)")
        spec = log_mel(mixed)
        ax = axes[row, 1]
        ax.imshow(spec, origin="lower", aspect="auto", cmap=SEQUENTIAL, extent=[0, 1, 0, spec.shape[0]],
                  vmin=spec.max() - 80, vmax=spec.max())
        _frequency_axis(ax)
        ax.set_title("What the systems see: log-mel of the query", loc="left")
        if row == 1:
            ax.set_xlabel("Time (s)")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "noise_mixing.png")
    plt.close(fig)
    for category, (recipe, share) in picked.items():
        print(category, recipe["noise_path"], recipe["noise_start_s"], f"loudest-quarter share {share:.2f}")
    print(OUT / "noise_mixing.png")


if __name__ == "__main__":
    main()
