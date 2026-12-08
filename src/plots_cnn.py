"""Figures that explain the neural fingerprint (model.py, segment_selector.py), one per component.

Illustration only: nothing here trains the model. Panels marked "illustrative"
use made-up numbers to show a mechanism; the others use real audio, the real
untrained model or its exact layer sizes.

    python src/plots_cnn.py   -> figures/cnn/
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import model
from features import log_mel
from plots import BLUE, GRID, ORANGE, SEQUENTIAL, TEXT, TEXT_SECONDARY, _frequency_axis, plt
from queries import load_queries, load_query
from segment_selector import SAMPLE_RATE, SegmentSelector

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures" / "cnn"
FAINT = "#b5b3ad"
DARK = "#0d366b"


def _box(ax, x, y, w, h, text, fc="white", ec=GRID, fontsize=9, weight="normal", color=TEXT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, weight=weight, color=color)


def _arrow(ax, start, end, color=TEXT):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.2))


# ---------- 1. training pairs ----------

def training_pairs_figure(out_file, seed=11):
    selector = SegmentSelector("train", seed=seed)
    pair = selector.sample()
    song = selector.songs[selector.songs["track_id"] == pair.track_id].iloc[0]
    audio = selector._load(song["path"])
    noise_row = selector.noises[selector.noises["filename"] == pair.noise_file].iloc[0]
    noise_audio = selector._load(noise_row["path"])
    n0 = round(pair.noise_start_s * SAMPLE_RATE)
    noise = noise_audio[n0:n0 + SAMPLE_RATE]

    fig = plt.figure(figsize=(10, 7.4), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[0.85, 1])
    ax = fig.add_subplot(grid[0, :])
    first = min(pair.start_s, pair.noisy_start_s)
    t0 = max(0.0, first - 1.5)
    t1 = min(len(audio) / SAMPLE_RATE, t0 + 5.0)
    spectrogram = log_mel(audio[int(t0 * SAMPLE_RATE):int(t1 * SAMPLE_RATE)])
    ax.imshow(spectrogram, origin="lower", aspect="auto", cmap=SEQUENTIAL, extent=[t0, t1, -0.5, 255.5])
    window = (first, first + 1.2)
    ax.axvspan(*window, color="white", alpha=0.35)
    ax.add_patch(Rectangle((pair.start_s, 140), 1.0, 110, fill=False, ec=BLUE, lw=2.5))
    ax.add_patch(Rectangle((pair.noisy_start_s, 5), 1.0, 110, fill=False, ec=ORANGE, lw=2.5))
    ax.text(pair.start_s + 0.03, 232, "clean crop (original)", color="white", fontsize=10, weight="bold")
    ax.text(pair.noisy_start_s + 0.03, 95, "crop that gets the noise", color="white", fontsize=10, weight="bold")
    offset_ms = 1000 * (pair.noisy_start_s - pair.start_s)
    ax.set_title(f"1. A random 1.2 s window (light) of a training song (track {pair.track_id}).\nTwo 1 s crops start "
                 f"at independent random points inside it: here {offset_ms:+.0f} ms apart\n(always within ±200 ms). "
                 "Boxes drawn at different heights only to keep them apart", loc="left")
    ax.set_xlabel("Time in the song (s)")
    _frequency_axis(ax)

    clean = audio[round(pair.start_s * SAMPLE_RATE):round(pair.start_s * SAMPLE_RATE) + SAMPLE_RATE]
    panels = [(clean, "2. Clean crop: what the index will store"),
              (noise, f"3. A random 1 s of training noise\n({noise_row['category']}, ESC-50 folds 1–3)"),
              (pair.noisy, f"4. Shifted crop + noise at {pair.snr_db:.1f} dB SNR\n(drawn uniformly in 0–10 dB)")]
    for column, (signal, title) in enumerate(panels):
        ax = fig.add_subplot(grid[1, column])
        ax.imshow(log_mel(signal), origin="lower", aspect="auto", cmap=SEQUENTIAL, extent=[-0.5, 31.5, -0.5, 255.5])
        ax.set_title(title, loc="left")
        ax.set_xlabel("Frame")
        if column == 0:
            _frequency_axis(ax)
        else:
            ax.set_yticks([])
    fig.text(0.01, -0.03, "Panels 2 and 4 form one positive pair: the model is trained to give them nearly the same "
             "fingerprint. Whatever differs between them (shift, noise) is what it learns to ignore.",
             fontsize=10, color=TEXT_SECONDARY)
    fig.savefig(out_file)
    plt.close(fig)


# ---------- 2. encoder ----------

def _stages():
    """(label, channels, freq, time, parameters) for the input and the 8 blocks of the real model."""
    encoder = model.FingerprintEncoder()
    x = torch.zeros(1, 1, 256, 32)
    stages = [("input", 1, 256, 32, 0)]
    with torch.no_grad():
        for i, block in enumerate(encoder.blocks):
            x = block(x)
            stages.append((f"block {i + 1}", x.shape[1], x.shape[2], x.shape[3],
                           sum(p.numel() for p in block.parameters())))
    return stages, encoder


def encoder_architecture_figure(out_file):
    stages, encoder = _stages()
    fig = plt.figure(figsize=(10, 7.2), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[1.25, 1])

    ax = fig.add_subplot(grid[0])
    ax.set_xlim(-0.6, len(stages) - 0.4)
    ax.set_ylim(-1.6, 11.4)
    ax.axis("off")
    for i, (label, channels, freq, time, _) in enumerate(stages):
        # Sides on a log2 scale so that 256 x 32 and 1 x 1 both stay visible.
        h = 0.8 + 0.85 * np.log2(freq)
        w = 0.12 + 0.11 * np.log2(time)
        shade = SEQUENTIAL(0.25 + 0.7 * np.log2(channels) / 10)
        depth = min(6, 1 + int(np.log2(channels)) // 2)
        for k in range(depth, 0, -1):  # a stack of sheets: more sheets = more channels
            ax.add_patch(Rectangle((i - w / 2 + 0.035 * k, 1.35 + 0.12 * k), w, h, fc=shade, ec="white", lw=0.8))
        ax.add_patch(Rectangle((i - w / 2, 1.35), w, h, fc=shade, ec=TEXT, lw=0.8))
        ax.text(i, 0.55, f"{freq}×{time}", ha="center", fontsize=10, weight="bold")
        ax.text(i, 0.05, f"{channels} channel{'s' if channels > 1 else ''}", ha="center", fontsize=9,
                color=TEXT_SECONDARY)
        ax.text(i, -0.5, label, ha="center", fontsize=9, color=TEXT_SECONDARY)
        if i:
            ax.annotate("", (i - 0.42, 3), (i - 0.62, 3), arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=1))
    ax.text(-0.55, 11.3, "Each block halves the frequency axis and (while it is longer than 1) the time axis,\nand the "
            "number of channels grows: the 256×32 spectrogram becomes 1,024 numbers\n(1024 channels × 1 × 1). Sizes "
            "drawn on a log scale.", fontsize=10.5, va="top")
    ax.text(-0.55, -1.25, "Shape = frequency × time of each feature map; channels = how many different feature maps "
            "(one per learned filter) the block outputs.", fontsize=9, color=TEXT_SECONDARY)

    ax = fig.add_subplot(grid[1])
    labels = [s[0] for s in stages[1:]]
    params = np.array([s[4] for s in stages[1:]]) / 1e6
    channels = [s[1] for s in stages[1:]]
    bars = ax.bar(labels, params, color=[SEQUENTIAL(0.25 + 0.7 * np.log2(c) / 10) for c in channels])
    for bar, p, c in zip(bars, params, channels):
        ax.text(bar.get_x() + bar.get_width() / 2, p + 0.1, f"{p:.2f} M\n({c} ch.)", ha="center", fontsize=9)
    head = sum(p.numel() for p in encoder.project.parameters()) / 1e6
    total = sum(p.numel() for p in encoder.parameters()) / 1e6
    ax.set_ylabel("Weights (millions)")
    ax.set_ylim(0, params.max() * 1.3)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"Weights per block: {total:.2f} M in all ({head:.2f} M in the projection head g).\nThe last two "
                 "blocks, with 1024 channels, hold three quarters of them", loc="left")
    fig.savefig(out_file)
    plt.close(fig)


def _grid(ax, x0, y0, rows, cols, size=0.3, fc="white"):
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(Rectangle((x0 + c * size, y0 + r * size), size, size, fc=fc, ec=FAINT, lw=0.6))


def separable_block_figure(out_file):
    stages, _ = _stages()
    fig = plt.figure(figsize=(10.5, 7.6), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
    s = 0.3

    ax = fig.add_subplot(grid[0, 0])
    ax.set_xlim(-0.2, 3.4), ax.set_ylim(-0.6, 3.0), ax.set_aspect("equal"), ax.axis("off")
    _grid(ax, 0, 0, 8, 8)
    for r in range(3):
        for c in range(3):
            ax.add_patch(Rectangle((1.2 + c * s, 1.2 + r * s), s, s, fc=FAINT, ec=TEXT, lw=0.8))
    ax.text(0, -0.45, "Ordinary 3×3 convolution: 9 weights per\ninput/output channel pair", fontsize=9)
    ax.set_title("a. A filter is a small window of weights\nslid over the grid; each output cell is a\nweighted sum "
                 "of the cells under it", loc="left", fontsize=10)

    ax = fig.add_subplot(grid[0, 1])
    ax.set_xlim(-0.2, 3.4), ax.set_ylim(-0.6, 3.0), ax.set_aspect("equal"), ax.axis("off")
    _grid(ax, 0, 0, 8, 8)
    for k, c0 in enumerate([1, 3]):
        for c in range(3):
            ax.add_patch(Rectangle(((c0 - 1 + c) * s, 4 * s), s, s, fc=BLUE if k == 0 else "#86b6ef", ec=TEXT, lw=0.8))
    ax.annotate("", (3 * s + 0.15, 5.6 * s), (1 * s + 0.15, 5.6 * s), arrowprops=dict(arrowstyle="-|>", lw=1))
    ax.text(0.2, 6.0 * s, "step of 2", fontsize=9)
    _grid(ax, 2.55, 0.6, 4, 4, size=0.15, fc="#cde2fb")
    ax.text(0, -0.45, "1×3 along time, stride 2 in time:\n3 weights, time axis halved (32 → 16)", fontsize=9)
    ax.set_title("b. Separable, step 1: a 1×3 filter\nlooks at 3 neighbouring frames of one band", loc="left",
                 fontsize=10)

    ax = fig.add_subplot(grid[0, 2])
    ax.set_xlim(-0.2, 3.4), ax.set_ylim(-0.6, 3.0), ax.set_aspect("equal"), ax.axis("off")
    _grid(ax, 0, 0, 8, 8)
    for k, r0 in enumerate([1, 3]):
        for r in range(3):
            ax.add_patch(Rectangle((4 * s, (r0 - 1 + r) * s), s, s, fc=ORANGE if k == 0 else "#f5b79e", ec=TEXT,
                                   lw=0.8))
    ax.text(0, -0.45, "3×1 along frequency, stride 2 in frequency:\n3 weights, frequency axis halved (256 → 128)",
            fontsize=9)
    ax.set_title("c. Separable, step 2: a 3×1 filter\nlooks at 3 neighbouring bands of one frame", loc="left",
                 fontsize=10)

    ax = fig.add_subplot(grid[1, :2])
    ax.set_xlim(0, 10), ax.set_ylim(0, 2.2), ax.axis("off")
    steps = [("conv 1×3\n(time)", "#cde2fb"), ("normalise", "#f0efec"), ("ReLU", "#f0efec"),
             ("conv 3×1\n(frequency)", "#fbd9cb"), ("normalise", "#f0efec"), ("ReLU", "#f0efec")]
    for i, (label, fc) in enumerate(steps):
        _box(ax, 0.15 + i * 1.65, 0.9, 1.35, 0.85, label, fc=fc, fontsize=9)
        if i:
            _arrow(ax, (0.15 + i * 1.65 - 0.28, 1.32), (0.15 + i * 1.65 - 0.02, 1.32))
    ax.text(0.15, 0.45, "One block = these 6 steps. ReLU keeps positive values and sets negative\nones to 0: "
            "without it, stacked convolutions would collapse into one linear operation.", fontsize=9,
            color=TEXT_SECONDARY, va="top")
    ax.set_title("d. One separable block, repeated 8 times with growing channel counts", loc="left", fontsize=10)

    ax = fig.add_subplot(grid[1, 2])
    blocks = range(1, 9)
    channels_in = [s_[1] for s_ in stages[:-1]]
    channels_out = [s_[1] for s_ in stages[1:]]
    separable = [3 * a * b + 3 * b * b for a, b in zip(channels_in, channels_out)]
    full = [9 * a * b for a, b in zip(channels_in, channels_out)]
    ax.bar(np.array(blocks) - 0.2, np.array(full) / 1e6, 0.4, color=FAINT, label="3×3 convolution")
    ax.bar(np.array(blocks) + 0.2, np.array(separable) / 1e6, 0.4, color=BLUE, label="1×3 then 3×1 (ours)")
    ax.set_xticks(list(blocks))
    ax.set_xlabel("Block")
    ax.set_ylabel("Weights (millions)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"e. Weights: {sum(full) / 1e6:.0f} M with 3×3 filters,\n{sum(separable) / 1e6:.0f} M separable "
                 "(convolutions only)", loc="left", fontsize=10)
    fig.savefig(out_file)
    plt.close(fig)


def normalisation_figure(out_file):
    queries = load_queries("val")
    row = queries[queries["snr_db"].isna()].iloc[0]
    x = torch.tensor(log_mel(load_query(row)), dtype=torch.float32)[None, None]
    torch.manual_seed(0)
    block = model.SeparableBlock(1, model.D)
    with torch.no_grad():
        raw = block.time_conv(x)
        normed = block.norm1(raw)
    fig = plt.figure(figsize=(13, 4.6), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25])

    for column, (title, which) in enumerate([("Batch normalisation (not used):\none channel, across the batch",
                                              "column"),
                                             ("Ours (GroupNorm with 1 group = layer\nnorm): one example, all channels",
                                              "row")]):
        ax = fig.add_subplot(grid[column])
        ax.set_xlim(-0.6, 6.4), ax.set_ylim(-1.3, 5.2), ax.set_aspect("equal"), ax.axis("off")
        for r in range(4):
            for c in range(6):
                chosen = (which == "column" and c == 2) or (which == "row" and r == 1)
                ax.add_patch(Rectangle((c, 3 - r), 0.9, 0.9, fc=ORANGE if chosen else "#f0efec", ec="white"))
        for r in range(4):
            ax.text(-0.15, 3.45 - r, f"ex. {r + 1}", ha="right", va="center", fontsize=8, color=TEXT_SECONDARY)
        ax.text(2.9, 4.2, "channels →", ha="center", fontsize=9, color=TEXT_SECONDARY)
        ax.text(0, -0.5, "Each square = all frequency × time values of one\nchannel for one example. Orange: averaged "
                "and\nrescaled together (mean 0, spread 1).", fontsize=8.5, va="top")
        ax.set_title(title, loc="left", fontsize=10)

    ax = fig.add_subplot(grid[2])
    bins = 60
    ax.hist(raw.numpy().ravel(), bins=bins, color=FAINT, alpha=0.8, label="after the convolution")
    ax.hist(normed.numpy().ravel(), bins=bins, color=BLUE, alpha=0.8, label="after normalisation")
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel("Value")
    ax.set_yticks([])
    ax.set_title("Real values in block 1 for one validation query (untrained\nweights): the normalisation recentres "
                 "them on 0 with spread 1,\nwhatever the loudness of the input", loc="left", fontsize=10)
    fig.savefig(out_file)
    plt.close(fig)


# ---------- 3. projection head ----------

def projection_head_figure(out_file):
    fig = plt.figure(figsize=(13, 5.2), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[2.3, 1])
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 12), ax.set_ylim(0, 6.3), ax.axis("off")
    ax.text(0.1, 6.05, "1,024 numbers from the encoder, cut into 128 groups of 8", fontsize=10, weight="bold")
    groups = [0, 1, 2, None, 127]
    for k, g in enumerate(groups):
        x0 = 0.3 + k * 2.3
        if g is None:
            ax.text(x0 + 0.8, 5.25, "· · ·", fontsize=16, ha="center")
            ax.text(x0 + 0.8, 2.6, "· · ·", fontsize=16, ha="center")
            continue
        for c in range(8):
            ax.add_patch(Rectangle((x0 + c * 0.2, 5.0), 0.2, 0.45, fc="#cde2fb", ec="white"))
        ax.text(x0 + 0.8, 4.75, f"group {g + 1}: numbers {8 * g + 1}–{8 * g + 8}", ha="center", fontsize=8,
                color=TEXT_SECONDARY)
        # A small network per group: 8 inputs -> 32 hidden (ELU) -> 1 output.
        for j in range(8):
            ax.plot([x0 + j * 0.2 + 0.1, x0 + 0.8], [5.0, 3.6], color=FAINT, lw=0.4)
        _box(ax, x0 + 0.2, 3.0, 1.2, 0.6, "32 units\n(ELU)", fc="#f0efec", fontsize=8)
        ax.plot([x0 + 0.8, x0 + 0.8], [3.0, 2.15], color=FAINT, lw=1)
        ax.add_patch(Rectangle((x0 + 0.6, 1.7), 0.4, 0.45, fc=ORANGE, ec="white"))
        ax.text(x0 + 0.8, 1.45, f"number {g + 1}", ha="center", fontsize=8, color=TEXT_SECONDARY)
    ax.text(0.1, 0.85, "Each group has its own small network (8 → 32 → 1): output number k only sees group k. "
            "128 outputs = the embedding,\nthen divided by its length (L2 normalisation) so that every fingerprint "
            "has length 1.", fontsize=9, va="top")
    ax.text(0.1, 0.05, "Weights: 128 × (8×32 + 32 + 32 + 1) = 41,088, against 131,200 for one ordinary layer "
            "1,024 → 128.", fontsize=9, color=TEXT_SECONDARY)

    ax = fig.add_subplot(grid[1])
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color=GRID, lw=1.5)
    raw = np.array([[1.7, 0.6], [0.45, 0.25], [-0.6, 1.4]])
    colors = [BLUE, "#86b6ef", ORANGE]
    for v, c in zip(raw, colors):
        u = v / np.linalg.norm(v)
        ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1, alpha=0.4, ls="--"))
        ax.annotate("", u, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
        ax.plot(*u, "o", color=c)
    ax.text(0.95, -0.25, "unit circle\n(in 128-d: a sphere)", fontsize=8, color=TEXT_SECONDARY)
    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 1.9), ax.set_ylim(-1.15, 1.7)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("L2 normalisation (2-d sketch): dashed = before,\nsolid = after. Only the direction is kept, so\n"
                 "similarity = cosine of the angle (−1 to 1)", loc="left", fontsize=10)
    fig.savefig(out_file)
    plt.close(fig)


# ---------- 4. loss ----------

def _example_similarities(n=4, seed=3):
    rng = np.random.default_rng(seed)
    sim = rng.uniform(-0.15, 0.45, size=(2 * n, 2 * n))
    sim = (sim + sim.T) / 2
    for i in range(n):
        sim[i, n + i] = sim[n + i, i] = rng.uniform(0.6, 0.85)
    sim[0, 3] = sim[3, 0] = 0.78  # a hard negative: another crop that sounds alike
    np.fill_diagonal(sim, 1.0)
    return sim


def ntxent_figure(out_file, n=4, temperature=0.05):
    sim = _example_similarities(n)
    labels = [f"clean {i + 1}" for i in range(n)] + [f"noisy {i + 1}" for i in range(n)]
    fig = plt.figure(figsize=(13, 5.4), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.2])
    ax = fig.add_subplot(grid[0])
    shown = np.where(np.eye(2 * n, dtype=bool), np.nan, sim)
    ax.imshow(shown, cmap=SEQUENTIAL, vmin=-0.2, vmax=1)
    for i in range(2 * n):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fc="#f0efec", ec="white"))
        ax.text(i, i, "×", ha="center", va="center", color=TEXT_SECONDARY)
        j = (i + n) % (2 * n)
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=2.5))
        for k in range(2 * n):
            if k != i:
                ax.text(k, i, f"{sim[i, k]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if sim[i, k] > 0.55 else TEXT)
    ax.set_xticks(range(2 * n), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(2 * n), labels, fontsize=8)
    ax.add_patch(Rectangle((-0.5, -0.5), 2 * n, 1, fill=False, ec=TEXT, lw=1.5))
    ax.set_title(f"a. A batch of N = {n} pairs gives 2N = {2 * n} fingerprints. Cell = cosine\nsimilarity of two "
                 "fingerprints. Orange: each one’s partner (the target).\n× : a crop is never compared with itself. "
                 "Illustrative values", loc="left", fontsize=10)

    ax = fig.add_subplot(grid[1])
    row = sim[0].copy()
    others = [k for k in range(2 * n) if k != 0]
    logits = row[others] / temperature
    prob = np.exp(logits - logits.max())
    prob /= prob.sum()
    target = others.index(n)
    colors = [ORANGE if k == target else FAINT for k in range(len(others))]
    bars = ax.bar([labels[k] for k in others], prob, color=colors)
    for bar, s_, p in zip(bars, row[others], prob):
        ax.text(bar.get_x() + bar.get_width() / 2, p + 0.02, f"cos {s_:.2f}\np = {p:.2f}", ha="center", fontsize=8)
    loss = -np.log(prob[target])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Probability given to each candidate")
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"b. Row “clean 1” (black frame on the left): divide each similarity by τ = {temperature},\n"
                 "softmax → a probability per candidate. Loss for this row = −log p(partner) = "
                 f"−log {prob[target]:.2f} = {loss:.2f}.\nThe batch loss is the mean over all 2N rows",
                 loc="left", fontsize=10)
    fig.savefig(out_file)
    plt.close(fig)


def temperature_figure(out_file, batch=64, seed=5):
    rng = np.random.default_rng(seed)
    negatives = np.sort(np.clip(rng.normal(0.1, 0.15, size=2 * batch - 2), -0.5, 0.9))[::-1]
    negatives[:3] = [0.68, 0.6, 0.52]  # a few hard negatives: similar-sounding crops
    positive = 0.75
    temperatures = [(0.5, FAINT), (0.1, "#86b6ef"), (0.05, BLUE), (0.01, DARK)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    shown = 15
    rank = np.arange(1, shown + 1)
    shares = {}
    for t, color in temperatures:
        logits = np.concatenate([[positive], negatives]) / t
        p = np.exp(logits - logits.max())
        p /= p.sum()
        weights = p[1:] / p[1:].sum()  # how the push is shared among negatives
        shares[t] = (p[0], weights[0], weights[:3].sum())
        ax.plot(rank, 100 * weights[:shown], "-o", ms=4, color=color, lw=2,
                label=f"τ = {t}" + (" (ours)" if t == model.TEMPERATURE else ""))
    ax.set_xticks(rank)
    ax.set_xlabel(f"The {shown} most similar negatives, from most to least similar (of 126 in a batch of 64 pairs)")
    ax.set_ylabel("Share of the push (%)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color=GRID)
    ax.set_title("a. How the loss shares its “push away” among the negatives (illustrative similarities:\n"
                 "partner 0.75, three hard negatives 0.68 / 0.60 / 0.52, the other 123 around 0.1)",
                 loc="left", fontsize=10)
    ax = axes[1]
    ax.axis("off")
    lines = ["τ        p(partner)   push on hardest   on top 3"]  # p(partner): 1 = loss 0
    for t, _ in temperatures:
        p0, w1, w3 = shares[t]
        lines.append(f"{t:<8} {p0:>8.2f}      {100 * w1:>8.0f}%       {100 * w3:>5.0f}%")
    ax.text(0, 0.95, "\n".join(lines), family="monospace", fontsize=10, va="top")
    ax.text(0, 0.42, "Similarities are divided by τ before the softmax.\nSmall τ: tiny similarity differences become "
            "large,\nso the few hard negatives get almost all the push.\nLarge τ: every negative is pushed a little; "
            "the\nhard ones barely more than the easy ones.", fontsize=10, va="top", color=TEXT_SECONDARY)
    ax.set_title("b. What one row of the loss sees", loc="left", fontsize=10)
    fig.savefig(out_file)
    plt.close(fig)


# ---------- 5. optimizer ----------

def optimizer_figure(out_file, steps=40):
    a, b = 1.0, 25.0  # loss = (a x^2 + b y^2) / 2: a long, narrow valley

    def grad(p):
        return np.array([a * p[0], b * p[1]])

    def run(update):
        p, state, path = np.array([-4.0, 1.2]), {}, []
        for t in range(1, steps + 1):
            path.append(p.copy())
            p = update(p, grad(p), state, t)
        path.append(p)
        return np.array(path)

    def sgd(p, g, state, t, lr=0.075):
        return p - lr * g

    def momentum(p, g, state, t, lr=0.012, beta=0.8):
        state["v"] = beta * state.get("v", 0) + g
        return p - lr * state["v"]

    def adam(p, g, state, t, lr=0.15, b1=0.8, b2=0.999, eps=1e-8):
        state["m"] = b1 * state.get("m", 0) + (1 - b1) * g
        state["v"] = b2 * state.get("v", 0) + (1 - b2) * g ** 2
        m_hat, v_hat = state["m"] / (1 - b1 ** t), state["v"] / (1 - b2 ** t)
        return p - lr * m_hat / (np.sqrt(v_hat) + eps)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    xs, ys = np.meshgrid(np.linspace(-4.5, 1.5, 300), np.linspace(-1.6, 1.6, 300))
    ax.contour(xs, ys, (a * xs ** 2 + b * ys ** 2) / 2, levels=np.geomspace(0.05, 40, 12), colors=GRID,
               linewidths=0.8)
    for (label, update), color in zip([("SGD: zigzags across the valley", sgd),
                                       ("SGD + momentum: smoother", momentum),
                                       ("Adam: per-weight step size", adam)], [FAINT, "#86b6ef", ORANGE]):
        path = run(update)
        ax.plot(path[:, 0], path[:, 1], "-o", ms=3, color=color, lw=1.5, label=label)
    ax.plot(0, 0, "*", ms=14, color=TEXT)
    ax.text(0.1, 0.12, "minimum", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_xlabel("weight 1 (gentle slope)")
    ax.set_ylabel("weight 2 (steep slope)")
    ax.set_title(f"a. {steps} steps of three optimizers on a toy loss with two weights (illustrative).\nReal training: "
                 "the same, with 14.66 M weights and a noisy gradient from each batch", loc="left", fontsize=10)

    ax = axes[1]
    epochs = np.linspace(0, 40, 400)
    warm = 2
    lr = np.where(epochs < warm, epochs / warm, 0.5 * (1 + np.cos(np.pi * (epochs - warm) / (40 - warm))))
    ax.plot(epochs, lr, color=BLUE, lw=2)
    ax.axvspan(0, warm, color="#cde2fb", alpha=0.6)
    ax.text(0.3, 0.5, "warm-up", fontsize=9, rotation=90)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate (× its peak value)")
    ax.grid(color=GRID)
    ax.set_title("b. A common schedule (illustrative): start small,\nramp up, then decay smoothly (cosine) so the "
                 "last\nsteps are small and fine-tune", loc="left", fontsize=10)
    fig.savefig(out_file)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    training_pairs_figure(OUT_DIR / "1_training_pairs.png")
    encoder_architecture_figure(OUT_DIR / "2a_encoder_architecture.png")
    separable_block_figure(OUT_DIR / "2b_separable_block.png")
    normalisation_figure(OUT_DIR / "2c_normalisation.png")
    projection_head_figure(OUT_DIR / "3_projection_head.png")
    ntxent_figure(OUT_DIR / "4a_ntxent.png")
    temperature_figure(OUT_DIR / "4b_temperature.png")
    optimizer_figure(OUT_DIR / "5_optimizer.png")
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
