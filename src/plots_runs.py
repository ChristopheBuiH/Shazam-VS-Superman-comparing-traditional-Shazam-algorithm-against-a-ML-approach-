"""Slide figures for the two CNN training runs (results/cnn_runs/run1, run2).

    python src/plots_runs.py   -> figures/cnn_runs/

Everything is read from the runs' epochs.csv / steps.csv and from Shazam's
validation summary: the same 2,000 validation queries for all three systems.
Colors follow the entity: run 1 blue, run 2 orange, Shazam gray (dashed).
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from plots import BLUE, GRID, ORANGE, TEXT, TEXT_SECONDARY, plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "cnn_runs"
OUT_DIR = ROOT / "figures" / "cnn_runs"
SHAZAM = "#8a8984"
SHAZAM_TUNED = "#4d4c48"
LIGHT = {"run1": "#9cc3ee", "run2": "#f5b08f"}  # training curves, lighter than validation
COLOR = {"run1": BLUE, "run2": ORANGE}
LABEL = {"run1": "Run 1", "run2": "Run 2"}
SNRS = [("10dB", "10 dB"), ("5dB", "5 dB"), ("0dB", "0 dB")]
QUERIES_PER_LEVEL = 500
DECISION_EPOCH = 15  # run 2 was decided while run 1 was at this epoch

plt.rcParams.update({"font.size": 12, "axes.titlesize": 12.5, "axes.labelsize": 11.5,
                     "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 10.5})


def load(name):
    return pd.read_csv(RUNS / name / "epochs.csv"), pd.read_csv(RUNS / name / "steps.csv")


def shazam_summary(name="shazam_untuned"):
    """Shazam's validation summary: untuned (initial values, as during training) or tuned ("shazam")."""
    table = pd.read_csv(ROOT / "results" / f"{name}_val_summary.csv")
    return table.assign(name=table["snr"].str.replace(" ", "")).set_index("name")


def wilson(p, n=QUERIES_PER_LEVEL, z=1.96):
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def best(epochs):
    return epochs.loc[epochs["selection_score"].idxmax()]


def _style(ax, title, xlabel="Epoch", ylabel=None):
    ax.set_title(title, loc="left", color=TEXT)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(5, dy), textcoords="offset points", va="center", fontsize=10.5, color=TEXT,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=color, lw=1))


def _save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=200)
    plt.close(fig)
    print(OUT_DIR / name)


# ---------- loss and learning rate ----------

def training_figure(name, out, reference=None):
    epochs, steps = load(name)
    fig, (loss, lr) = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
    if reference is not None:
        ref, _ = load(reference)
        loss.plot(ref["epoch"], ref["val_loss"], color=COLOR[reference], lw=1.3, alpha=0.55,
                  label=f"{LABEL[reference]} validation (for reference)")
    loss.plot(epochs["epoch"], epochs["train_loss"], color=LIGHT[name], lw=2.2, label="training (mean of the epoch)")
    loss.plot(epochs["epoch"], epochs["val_loss"], color=COLOR[name], lw=2.2, marker="o", ms=3,
              label="validation (3,200 fixed pairs)")
    if reference is None:
        _end_label(loss, epochs["epoch"].iloc[-1], epochs["train_loss"].iloc[-1], "training", LIGHT[name], dy=-10)
        _end_label(loss, epochs["epoch"].iloc[-1], epochs["val_loss"].iloc[-1], "validation", COLOR[name], dy=10)
    loss.set_yscale("log")
    loss.set_xlim(0, 69)
    loss.legend(frameon=False, loc="upper right")
    _style(loss, f"a. {LABEL[name]}: NT-Xent loss per epoch (log scale)", ylabel="Loss")

    if reference is not None:
        _, ref_steps = load(reference)
        lr.plot(ref_steps["step"] / 328, ref_steps["lr"], color=COLOR[reference], lw=1.3, alpha=0.55,
                label=f"{LABEL[reference]} (60 epochs)")
    lr.plot(steps["step"] / 328, steps["lr"], color=COLOR[name], lw=2.2,
            label=f"{LABEL[name]} ({len(epochs)} epochs)")
    lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    lr.set_xlim(0, 62)
    lr.legend(frameon=False, loc="lower left")
    _style(lr, "b. Learning rate: cosine decay, 2·10⁻⁵ → 10⁻⁷", ylabel="Learning rate")
    _save(fig, out)


# ---------- what happens inside a batch ----------

def batch_figure(name, out, reference=None):
    epochs, _ = load(name)
    ref = load(reference)[0] if reference is not None else None
    fig, (sims, top1, dims) = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    if ref is not None:
        sims.plot(ref["epoch"], ref["val_pos_sim"], color=COLOR[reference], lw=1.2, alpha=0.5)
        sims.plot(ref["epoch"], ref["val_hardest_neg_sim"], color=COLOR[reference], lw=1.2, alpha=0.5, ls="--")
    sims.plot(epochs["epoch"], epochs["val_pos_sim"], color=COLOR[name], lw=2.2)
    sims.plot(epochs["epoch"], epochs["val_hardest_neg_sim"], color=COLOR[name], lw=2.2, ls="--")
    last = epochs.iloc[-1]
    _end_label(sims, last["epoch"], last["val_pos_sim"], "partner", COLOR[name])
    _end_label(sims, last["epoch"], last["val_hardest_neg_sim"], "closest\nwrong", COLOR[name])
    sims.set_ylim(0.3, 1.0)
    sims.set_xlim(0, 75)
    _style(sims, "a. Cosine similarity (validation pairs)", ylabel="Similarity")

    if ref is not None:
        top1.plot(ref["epoch"], 100 * ref["val_top1_in_batch"], color=COLOR[reference], lw=1.2, alpha=0.5,
                  label=f"{LABEL[reference]}, validation")
    top1.plot(epochs["epoch"], 100 * epochs["train_top1_in_batch"], color=LIGHT[name], lw=2.2,
              label=f"{LABEL[name]}, training")
    top1.plot(epochs["epoch"], 100 * epochs["val_top1_in_batch"], color=COLOR[name], lw=2.2,
              label=f"{LABEL[name]}, validation")
    top1.set_ylim(75, 100)
    top1.legend(frameon=False, loc="lower right")
    _style(top1, "b. Partner ranked first of 127 (%)", ylabel="%")

    if ref is not None:
        dims.plot(ref["epoch"], ref["effective_dims"], color=COLOR[reference], lw=1.2, alpha=0.5,
                  label=LABEL[reference])
    dims.plot(epochs["epoch"], epochs["effective_dims"], color=COLOR[name], lw=2.2, label=LABEL[name])
    dims.set_ylim(0, 128)
    dims.set_yticks([0, 32, 64, 96, 128])
    if ref is not None:
        dims.legend(frameon=False, loc="upper left")
    dims.text(0.97, 0.05, f"similarity of random\nindexed segments: {last['index_mean_sim']:.2f}\n(1 = collapse)",
              transform=dims.transAxes, ha="right", fontsize=10, color=TEXT_SECONDARY)
    _style(dims, "c. Fingerprint dimensions used (of 128)", ylabel="Effective dimensions")
    _save(fig, out)


# ---------- validation retrieval, per noise level ----------

def validation_figure(names, out):
    shazam = shazam_summary()
    runs = {name: load(name)[0] for name in names}
    fig, axes = plt.subplots(2, 3, figsize=(12, 4.6), layout="constrained", sharex=True)
    for row, (metric, shazam_column, label) in enumerate(
            [("recall1", "recall_at_1", "Recall@1 (%)"), ("position", "position_accuracy", "Position ±0.5 s (%)")]):
        for column, (key, title) in enumerate(SNRS):
            ax = axes[row, column]
            value = 100 * shazam.loc[key, shazam_column]
            ax.axhline(value, color=SHAZAM, lw=1.8, ls="--")
            ax.annotate("Shazam", (60, value), xytext=(0, -4), textcoords="offset points", va="top", ha="right",
                        fontsize=10, color=TEXT_SECONDARY)
            for name, epochs in runs.items():
                ax.plot(epochs["epoch"], 100 * epochs[f"{metric}_{key}"], color=COLOR[name], lw=2,
                        label=LABEL[name])
                top = best(epochs)
                ax.plot(top["epoch"], 100 * top[f"{metric}_{key}"], "o", color=COLOR[name], ms=6, mec="white", mew=1.5)
            low = min(value, *(100 * e[f"{metric}_{key}"].min() for e in runs.values()))
            ax.set_ylim(max(0, low - 4), 100)
            _style(ax, f"{label}, {title}" if column == 0 else title, xlabel="Epoch" if row == 1 else None)
    handles = [plt.Line2D([], [], color=COLOR[n], lw=2, marker="o", ms=6, mec="white", label=f"{LABEL[n]} (dot: kept epoch)")
               for n in names] + [plt.Line2D([], [], color=SHAZAM, lw=1.8, ls="--", label="Shazam (untuned)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False)
    _save(fig, out)


# ---------- best epoch against Shazam ----------

def comparison_figure(names, out, with_tuned=False):
    shazam = shazam_summary()
    tuned = shazam_summary("shazam") if with_tuned else None
    tops = {name: best(load(name)[0]) for name in names}
    keys = [("clean", "Clean")] + SNRS
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    width = 0.8 / (1 + len(names) + with_tuned)
    for ax, (metric, shazam_column, title) in zip(axes, [
            ("recall1", "recall_at_1", "a. Recall@1: right song ranked first (%)"),
            ("position", "position_accuracy", "b. Position: right song and start within ±0.5 s (%)")]):
        systems = [("Shazam (untuned)", SHAZAM, [shazam.loc[k, shazam_column] for k, _ in keys])]
        if with_tuned:
            systems.append(("Shazam (tuned, ±2 × ±4)", SHAZAM_TUNED, [tuned.loc[k, shazam_column] for k, _ in keys]))
        systems += [(f"CNN {LABEL[n].lower()}, epoch {int(t['epoch'])}", COLOR[n], [t[f'{metric}_{k}'] for k, _ in keys])
                    for n, t in tops.items()]
        for i, (label, color, values) in enumerate(systems):
            x = np.arange(len(keys)) + (i - (len(systems) - 1) / 2) * width
            values = np.array(values)
            lows, highs = zip(*(wilson(v) for v in values))
            ax.bar(x, 100 * values, width * 0.92, color=color, label=label, zorder=2)
            ax.errorbar(x, 100 * values, yerr=np.clip([100 * (values - np.array(lows)), 100 * (np.array(highs) - values)], 0, None), fmt="none",
                        ecolor=TEXT, elinewidth=0.9, capsize=2, zorder=3)
            for xi, v, high in zip(x, values, highs):
                ax.text(xi, 100 * high + 0.8, "100" if v >= 0.9995 else f"{100 * v:.1f}", ha="center", va="bottom",
                        fontsize=(7.5 if len(systems) > 3 else 9) if len(systems) > 2 else 10, color=TEXT)
        ax.set_xticks(np.arange(len(keys)), [k for _, k in keys])
        ax.set_ylim(50, 106)
        _style(ax, title, xlabel="Noise level of the query (500 queries each)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False)
    _save(fig, out)


def comparison_to_minus10(out):
    """Both runs against both Shazams from clean queries down to -10 dB: the validation queries
    plus the harder set, every number from evaluate.py's summaries (same queries for all)."""
    systems = [("shazam_untuned", "Shazam (untuned)", SHAZAM), ("shazam", "Shazam (tuned, ±2 × ±4)", SHAZAM_TUNED),
               ("cnn_run1", "CNN run 1, epoch 59", COLOR["run1"]), ("cnn_run2", "CNN run 2, epoch 48", COLOR["run2"])]
    keys = ["clean", "10 dB", "5 dB", "0 dB", "-5 dB", "-10 dB"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    width = 0.8 / len(systems)
    for ax, (column, title) in zip(axes, [("recall_at_1", "a. Recall@1: right song ranked first (%)"),
                                          ("position_accuracy", "b. Position: right song and start within ±0.5 s (%)")]):
        for i, (name, label, color) in enumerate(systems):
            table = pd.concat([pd.read_csv(ROOT / "results" / f"{name}_val_summary.csv"),
                               pd.read_csv(ROOT / "results" / f"{name}_val_hard_summary.csv")]).set_index("snr").loc[keys]
            values = table[column].to_numpy()
            x = np.arange(len(keys)) + (i - (len(systems) - 1) / 2) * width
            lows, highs = zip(*(wilson(v) for v in values))
            ax.bar(x, 100 * values, width * 0.92, color=color, label=label, zorder=2)
            ax.errorbar(x, 100 * values, yerr=np.clip([100 * (values - np.array(lows)), 100 * (np.array(highs) - values)], 0, None),
                        fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=1.5, zorder=3)
            for xi, v in zip(x, values):
                ax.text(xi, 2, "100" if v >= 0.9995 else f"{100 * v:.0f}", ha="center", va="bottom", fontsize=6.5,
                        color="white", rotation=90)
        ax.axvspan(3.5, 5.5, color=GRID, alpha=0.45, zorder=0)
        ax.text(4.5, 101, "harder set", ha="center", va="bottom", fontsize=9, color=TEXT_SECONDARY)
        ax.set_xticks(np.arange(len(keys)), ["Clean"] + [k.replace("-", "−") for k in keys[1:]])
        ax.set_xlim(-0.5, 5.5)
        ax.set_ylim(0, 108)
        _style(ax, title, xlabel="Noise level of the query (500 queries each)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False)
    _save(fig, out)


# ---------- why run 2: the evidence at epoch 15 of run 1 ----------

def decision_figure(out):
    epochs, _ = load("run1")
    shazam = shazam_summary()
    at = epochs[epochs["epoch"] == DECISION_EPOCH].iloc[0]
    early = epochs[epochs["epoch"] <= DECISION_EPOCH]
    fig, (bars, top1, snr) = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained",
                                          gridspec_kw={"width_ratios": [1.1, 1, 1]})
    x = np.arange(len(SNRS))
    for i, (label, color, values) in enumerate([
            ("Shazam", SHAZAM, [shazam.loc[k, "recall_at_1"] for k, _ in SNRS]),
            (f"Run 1, epoch {DECISION_EPOCH}", BLUE, [at[f"recall1_{k}"] for k, _ in SNRS])]):
        xs = x + (i - 0.5) * 0.38
        bars.bar(xs, [100 * v for v in values], 0.35, color=color, label=label, zorder=2)
        for xi, v in zip(xs, values):
            bars.text(xi, 100 * v + 0.6, f"{100 * v:.1f}", ha="center", va="bottom", fontsize=10)
    bars.set_xticks(x, [t for _, t in SNRS])
    bars.set_ylim(60, 104)
    bars.legend(frameon=False, loc="upper right")
    _style(bars, "a. Recall@1 (%), validation", xlabel="Query noise level")

    top1.plot(early["epoch"], 100 * early["train_top1_in_batch"], color=LIGHT["run1"], lw=2.2, label="training")
    top1.plot(early["epoch"], 100 * early["val_top1_in_batch"], color=BLUE, lw=2.2, label="validation")
    top1.axhline(100, color=GRID, lw=1)
    _end_label(top1, DECISION_EPOCH, 100 * at["train_top1_in_batch"], f"{100 * at['train_top1_in_batch']:.0f}%",
               LIGHT["run1"], dy=-8)
    top1.set_ylim(75, 101)
    top1.set_xlim(0, 18)
    top1.legend(frameon=False, loc="lower right")
    top1.set_xticks([0, 5, 10, 15])
    _style(top1, "b. Partner ranked first of 127 (%)")

    for i, (name, low) in enumerate([("run1", 0), ("run2", -5)]):
        snr.barh(i, 10 - low, left=low, height=0.5, color=COLOR[name], zorder=2)
        snr.text(low + (10 - low) / 2, i, f"{LABEL[name]}: {low:g} to 10 dB".replace("-", "−"), ha="center", va="center", color="white",
                 fontsize=11, weight="bold")
    for level in (10, 5, 0):
        snr.axvline(level, color=TEXT_SECONDARY, lw=1, ls=":", zorder=1)
    snr.text(-5.6, 1.5, "dotted: noise levels of the\nvalidation queries", ha="left", va="center", fontsize=10,
             color=TEXT_SECONDARY, bbox=dict(fc="white", ec="none", pad=1))
    snr.set_yticks([])
    snr.set_ylim(-0.6, 1.8)
    snr.set_xlim(-6, 11)
    snr.set_xticks([-5, 0, 5, 10])
    _style(snr, "c. Training noise (uniform SNR)", xlabel="SNR of the training pair (dB)")
    _save(fig, out)


def main():
    training_figure("run1", "run1_1_training.png")
    batch_figure("run1", "run1_2_batch.png")
    validation_figure(["run1"], "run1_3_validation.png")
    comparison_figure(["run1"], "run1_4_vs_shazam.png")
    decision_figure("run2_0_decision.png")
    training_figure("run2", "run2_1_training.png", reference="run1")
    batch_figure("run2", "run2_2_batch.png", reference="run1")
    validation_figure(["run1", "run2"], "run2_3_validation.png")
    comparison_figure(["run1", "run2"], "run2_4_all_vs_shazam.png")
    if (ROOT / "results" / "shazam_val_summary.csv").exists():
        comparison_figure(["run1", "run2"], "run2_5_all_vs_both_shazams.png", with_tuned=True)
    if (ROOT / "results" / "shazam_val_hard_summary.csv").exists():
        comparison_to_minus10("run2_6_all_vs_both_shazams_to_minus10.png")


if __name__ == "__main__":
    main()
