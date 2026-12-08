"""Train the neural fingerprint (model.py) and validate it after every epoch.

    python src/train.py run1 --epochs 60         new run
    python src/train.py run1 --resume            continue after an interruption
    python src/train.py smoke --epochs 2 --steps 20   quick check of the whole loop
    python src/train.py run2 --epochs 50 --snr-min -5   harder training noise (-5 to 10 dB)

Protocol (decided 2026-12-06, see report_notes/decisions_handout.md):
  Training pairs: segment_selector.py, as in Chang et al. (2021) section 3.2
    without impulse responses or masking: a 1.2 s window of a training song,
    a clean and a noisy 1 s crop offset by up to +/-200 ms, noise_train mixed
    at 0-10 dB (lower bound set by --snr-min; the validation pairs and queries
    never change). BATCH_PAIRS pairs per batch, all from different songs. One
    epoch = PAIRS_PER_SONG pairs per song (21,000), drawn fresh every epoch.
  Optimizer: Adam. Learning rate 1e-4 * N / 640 with N = 2 * BATCH_PAIRS crops
    (the paper's rule), cosine decay to 1e-7 over the whole run, no warm-up.
  Validation after every epoch, on the validation songs only:
    - loss on fixed pairs (VAL_PAIRS_PER_SONG per song, noise_val, fixed
      seed), batched like training;
    - retrieval: the 2,000 queries of queries/val.csv (the ones Shazam is
      scored on) against an index of the 100 validation songs, one
      fingerprint every 0.5 s, exact search; recall@1, position accuracy
      (+/-0.5 s) and recall@5 per SNR level.
  Best checkpoint: highest mean recall@1 over 10, 5 and 0 dB (clean queries
  are near 100% and do not separate checkpoints).
  Safety rules, fixed in advance:
    - non-finite loss: reload the last checkpoint, halve the learning rate,
      redo the epoch. A second time: stop.
    - after epoch 2, mean training loss still above 95% of its starting value
      ln(2N - 1): stop (a bug, or a learning rate far too low).

Writes results/cnn_runs/<name>/: config.json, steps.csv (one row per step),
epochs.csv (one row per epoch), dashboard.png, decisions.md, train.log,
val_queries_best.csv and checkpoints/ (last.pt to resume, best.pt, and the
weights every SNAPSHOT_EVERY epochs).
"""
import argparse
import json
import math
import platform
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from features import log_mel
from model import TEMPERATURE, FingerprintEncoder, nt_xent
from queries import load_queries, load_query
from segment_selector import DEFAULT_SNR_RANGE_DB, SAMPLE_RATE, SEGMENT_SAMPLES, SegmentSelector

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "results" / "cnn_runs"
CACHE_FILE = ROOT / "data" / "cache" / "cnn_validation_v1.npz"

BATCH_PAIRS = 64
PAIRS_PER_SONG = 30  # 700 songs x 30 = 21,000 pairs = 328 batches per epoch
LEARNING_RATE = 1e-4 * (2 * BATCH_PAIRS) / 640
FINAL_LEARNING_RATE = 1e-7
EPOCHS = 60
SEED = 6314
VAL_PAIRS_PER_SONG = 32  # 100 validation songs x 32 = 3,200 pairs
INDEX_HOP_S = 0.5
POSITION_TOLERANCE_S = 0.5
SELECTION_SNRS = [10.0, 5.0, 0.0]
SNAPSHOT_EVERY = 10
EMBED_BATCH = 128
STALL_FRACTION = 0.95
STALL_CHECK_EPOCH = 2
PRINT_EVERY = 41


class Stop(Exception):
    """A safety rule ended the run."""


class NonFiniteLoss(Exception):
    pass


# ---------------------------------------------------------------- data

def song_batches(rng, n_songs, per_song, batch):
    """Batches of song indices: every song per_song times in all, never twice in one batch."""
    pending = deque(np.concatenate([rng.permutation(n_songs) for _ in range(per_song)]).tolist())
    batches = []
    while len(pending) >= batch:
        chosen, skipped = [], []
        while len(chosen) < batch and pending:
            song = pending.popleft()
            (skipped if song in chosen else chosen).append(song)
        pending.extendleft(reversed(skipped))
        if len(chosen) < batch:
            break
        batches.append(chosen)
    return batches


def pair_features(selector, songs):
    """Log-mel of a clean and a noisy crop for each song: two arrays (n, 1, 256, 32)."""
    clean, noisy = [], []
    for song in songs:
        pair = selector.sample(song)
        clean.append(log_mel(pair.clean))
        noisy.append(log_mel(pair.noisy))
    return np.stack(clean)[:, None], np.stack(noisy)[:, None]


class BatchProducer:
    """Builds the batches of one epoch in a background thread while the GPU trains."""

    def __init__(self, selector, batches, depth=8):
        self.batches, self.queue, self.stopped = batches, queue.Queue(depth), threading.Event()
        self.thread = threading.Thread(target=self._run, args=(selector,), daemon=True)
        self.thread.start()

    def _run(self, selector):
        try:
            for songs in self.batches:
                item = pair_features(selector, songs)
                while not self.stopped.is_set():
                    try:
                        self.queue.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        pass
                if self.stopped.is_set():
                    return
        except BaseException as error:  # handed to the training loop
            self.queue.put(error)

    def __iter__(self):
        for _ in self.batches:
            item = self.queue.get()
            if isinstance(item, BaseException):
                raise item
            yield item

    def stop(self):
        self.stopped.set()


def validation_data(log):
    """Fixed validation material as log-mel arrays, computed once and cached on disk."""
    if CACHE_FILE.exists():
        data = dict(np.load(CACHE_FILE))
        log(f"validation features loaded from {CACHE_FILE.relative_to(ROOT)}")
        return data
    log("computing validation features (once)...")
    selector = SegmentSelector("val", seed=SEED)
    selector.preload()
    batches = song_batches(np.random.default_rng([SEED, 1]), len(selector.songs), VAL_PAIRS_PER_SONG, BATCH_PAIRS)
    pairs = [pair_features(selector, songs) for songs in batches]

    index, index_track, index_start, offsets = [], [], [], []
    hop = int(INDEX_HOP_S * SAMPLE_RATE)
    for song in selector.songs.itertuples():
        audio = selector._load(song.path)
        offsets.append(len(index))
        for start in range(0, len(audio) - SEGMENT_SAMPLES + 1, hop):
            index.append(log_mel(audio[start : start + SEGMENT_SAMPLES]))
            index_track.append(song.track_id)
            index_start.append(start / SAMPLE_RATE)

    table = load_queries("val")
    order = table.sort_values(["path", "query_id"]).index  # keeps each song in the audio cache
    query_features = np.empty((len(table), 1) + index[0].shape, dtype=np.float32)
    for i in order:
        query_features[i, 0] = log_mel(load_query(table.loc[i]))

    data = {
        "pair_clean": np.stack([c for c, _ in pairs]), "pair_noisy": np.stack([n for _, n in pairs]),
        "index": np.stack(index)[:, None], "index_track": np.array(index_track),
        "index_start": np.array(index_start), "song_offsets": np.array(offsets),
        "song_ids": selector.songs["track_id"].to_numpy(), "queries": query_features,
        "query_track": table["track_id"].to_numpy(), "query_start": table["start_s"].to_numpy(),
        "query_snr": table["snr_db"].to_numpy(dtype=float), "query_id": table["query_id"].to_numpy(),
    }
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_FILE, **data)
    return data


# ---------------------------------------------------------------- measurements

def batch_stats(z):
    """For a batch of 2n fingerprints (clean then noisy, on the CPU): mean similarity to
    the partner, mean similarity to the closest wrong crop, and how often the partner
    is the closest of all."""
    n2 = len(z)
    partner = (torch.arange(n2) + n2 // 2) % n2
    similarity = z @ z.T
    similarity.fill_diagonal_(-2.0)
    positive = similarity[torch.arange(n2), partner]
    others = similarity.clone()
    others[torch.arange(n2), partner] = -2.0
    return (positive.mean().item(), others.max(1).values.mean().item(),
            (similarity.argmax(1) == partner).float().mean().item())


@torch.no_grad()
def embed(model, device, features):
    out = [model(torch.from_numpy(features[i : i + EMBED_BATCH]).to(device)).cpu()
           for i in range(0, len(features), EMBED_BATCH)]
    return torch.cat(out).numpy()


def snr_name(snr_db):
    return "clean" if np.isnan(snr_db) else f"{snr_db:g}dB"


@torch.no_grad()
def validate(model, device, val):
    model.eval()
    losses, stats = [], []
    for clean, noisy in zip(val["pair_clean"], val["pair_noisy"]):
        z = model(torch.from_numpy(np.concatenate([clean, noisy])).to(device))
        losses.append(nt_xent(z[: len(clean)], z[len(clean) :]).item())
        stats.append(batch_stats(z.cpu()))
    index = embed(model, device, val["index"])
    queries = embed(model, device, val["queries"])
    model.train()

    similarity = queries @ index.T  # exact search: every query against every indexed segment
    best = similarity.argmax(1)
    predicted, estimated_start = val["index_track"][best], val["index_start"][best]
    song_scores = np.maximum.reduceat(similarity, val["song_offsets"], axis=1)  # best segment per song
    column = {track: i for i, track in enumerate(val["song_ids"])}
    true_column = np.array([column[track] for track in val["query_track"]])
    true_score = song_scores[np.arange(len(queries)), true_column]
    rank = 1 + (song_scores > true_score[:, None]).sum(1)
    hit = predicted == val["query_track"]
    per_query = pd.DataFrame({
        "query_id": val["query_id"], "track_id": val["query_track"], "snr_db": val["query_snr"],
        "true_start_s": val["query_start"], "predicted": predicted, "estimated_start_s": estimated_start,
        "hit": hit, "position_hit": hit & (np.abs(estimated_start - val["query_start"]) <= POSITION_TOLERANCE_S),
        "rank_of_true": rank, "true_score": true_score, "top_score": similarity.max(1),
    })

    # Spread of the indexed fingerprints: mean similarity between random segments, and
    # how many of the 128 dimensions are really used (participation ratio of the covariance).
    rng = np.random.default_rng(0)
    a, b = rng.integers(len(index), size=(2, 5000))
    eigen = np.clip(np.linalg.eigvalsh(np.cov(index.T)), 0, None)
    metrics = {
        "val_loss": float(np.mean(losses)),
        "val_pos_sim": float(np.mean([s[0] for s in stats])),
        "val_hardest_neg_sim": float(np.mean([s[1] for s in stats])),
        "val_top1_in_batch": float(np.mean([s[2] for s in stats])),
        "index_mean_sim": float(np.mean(np.sum(index[a] * index[b], axis=1))),
        "effective_dims": float(eigen.sum() ** 2 / (eigen**2).sum()),
    }
    snrs = per_query["snr_db"].fillna(np.inf)
    for snr_db in sorted(snrs.unique(), reverse=True):
        group = per_query[snrs == snr_db]
        name = snr_name(np.nan if np.isinf(snr_db) else snr_db)
        metrics[f"recall1_{name}"] = float(group["hit"].mean())
        metrics[f"position_{name}"] = float(group["position_hit"].mean())
        metrics[f"recall5_{name}"] = float((group["rank_of_true"] <= 5).mean())
    metrics["selection_score"] = float(np.mean([metrics[f"recall1_{snr_name(s)}"] for s in SELECTION_SNRS]))
    return metrics, per_query


# ---------------------------------------------------------------- run bookkeeping

def to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu(v) for v in obj]
    return obj


def save(obj, path):
    """Write then rename, so an interruption never leaves a half-written checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def learning_rate(step, total_steps, scale):
    progress = min(step / max(total_steps, 1), 1.0)
    return scale * (FINAL_LEARNING_RATE + (LEARNING_RATE - FINAL_LEARNING_RATE) * 0.5 * (1 + math.cos(math.pi * progress)))


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ""


def get_device():
    try:
        import torch_directml
        return torch_directml.device(), torch_directml.device_name(0)
    except ImportError:
        if torch.cuda.is_available():
            return torch.device("cuda"), torch.cuda.get_device_name(0)
        return torch.device("cpu"), platform.processor()


class Run:
    def __init__(self, run_dir):
        self.dir = run_dir
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.log_file = open(run_dir / "train.log", "a", encoding="utf8")

    def log(self, text):
        line = f"{datetime.now():%H:%M:%S}  {text}"
        print(line, flush=True)
        self.log_file.write(line + "\n")
        self.log_file.flush()

    def decision(self, epoch, seen, rule, action):
        with open(self.dir / "decisions.md", "a", encoding="utf8") as f:
            f.write(f"## {datetime.now():%Y-%m-%d %H:%M} — epoch {epoch}\n- **Seen:** {seen}\n"
                    f"- **Rule:** {rule}\n- **Action:** {action}\n\n")
        self.log(f"DECISION: {action}")

    def append(self, name, rows):
        path = self.dir / name
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)

    def drop_after(self, name, epoch):
        """Remove rows of epochs that were not completed (after a crash or a restart)."""
        path = self.dir / name
        if path.exists():
            table = pd.read_csv(path)
            table[table["epoch"] <= epoch].to_csv(path, index=False)


def draw(run):
    try:
        import plots_training
        plots_training.dashboard(run.dir)
    except Exception as error:  # a figure must never stop training
        run.log(f"dashboard not drawn: {error!r}")


# ---------------------------------------------------------------- training

def train_epoch(model, optimizer, device, selector, epoch, config, state, run):
    rng = np.random.default_rng([SEED, epoch])
    selector.rng = np.random.default_rng([SEED, epoch, 1])
    batches = song_batches(rng, len(selector.songs), PAIRS_PER_SONG, BATCH_PAIRS)[: config["steps_per_epoch"]]
    producer = BatchProducer(selector, batches)
    rows, waited, start = [], 0.0, time.perf_counter()
    try:
        ready = time.perf_counter()
        for i, (clean, noisy) in enumerate(producer):
            got = time.perf_counter()
            wait = got - ready
            waited += wait
            lr = learning_rate(state["step"], config["total_steps"], state["lr_scale"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            z = model(torch.from_numpy(np.concatenate([clean, noisy])).to(device))
            loss = nt_xent(z[: len(clean)], z[len(clean) :])
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise NonFiniteLoss(f"loss {loss_value} at epoch {epoch}, step {state['step']}")
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.sqrt(sum((p.grad**2).sum() for p in model.parameters() if p.grad is not None)).item()
            optimizer.step()
            pos, hardest, top1 = batch_stats(z.detach().cpu())
            state["step"] += 1
            ready = time.perf_counter()
            rows.append({"epoch": epoch, "step": state["step"], "loss": loss_value, "lr": lr, "grad_norm": grad_norm,
                         "pos_sim": pos, "hardest_neg_sim": hardest, "top1_in_batch": top1,
                         "data_wait_s": wait, "step_s": ready - got})
            if (i + 1) % PRINT_EVERY == 0 or i + 1 == len(batches):
                recent = pd.DataFrame(rows[-PRINT_EVERY:])
                elapsed = time.perf_counter() - start
                run.log(f"epoch {epoch} step {i + 1}/{len(batches)}  loss {recent['loss'].mean():.3f}  "
                        f"partner first {recent['top1_in_batch'].mean():.0%}  lr {lr:.2e}  "
                        f"{elapsed / (i + 1):.2f} s/step (waiting for data {waited / elapsed:.0%})")
    finally:
        producer.stop()
    return rows, time.perf_counter() - start, waited


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--steps", type=int, default=None, help="limit steps per epoch (smoke test)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--snr-min", type=float, default=DEFAULT_SNR_RANGE_DB[0],
                        help="lowest training SNR in dB (default %(default)g; the highest stays "
                             f"{DEFAULT_SNR_RANGE_DB[1]:g})")
    args = parser.parse_args()

    run_dir = RUNS_DIR / args.name
    if run_dir.exists() and not args.resume:
        raise SystemExit(f"{run_dir} exists: pass --resume to continue it, or choose another name")
    run = Run(run_dir)
    device, device_name = get_device()
    torch.manual_seed(SEED)

    if args.resume:
        config = json.loads((run_dir / "config.json").read_text())
        snr_range_db = tuple(config["snr_range_db"])
    else:
        snr_range_db = (args.snr_min, DEFAULT_SNR_RANGE_DB[1])
    selector = SegmentSelector("train", snr_range_db=snr_range_db, seed=SEED)
    full_steps = len(selector.songs) * PAIRS_PER_SONG // BATCH_PAIRS
    if not args.resume:
        steps = min(args.steps or full_steps, full_steps)
        config = {
            "name": args.name, "started": f"{datetime.now():%Y-%m-%d %H:%M}", "git_commit": git_commit(),
            "device": device_name, "torch": torch.__version__, "python": sys.version.split()[0],
            "epochs": args.epochs, "steps_per_epoch": steps, "total_steps": args.epochs * steps,
            "batch_pairs": BATCH_PAIRS, "pairs_per_song_per_epoch": PAIRS_PER_SONG,
            "train_songs": len(selector.songs), "optimizer": "Adam", "learning_rate": LEARNING_RATE,
            "final_learning_rate": FINAL_LEARNING_RATE, "schedule": "cosine, no warm-up",
            "temperature": TEMPERATURE, "snr_range_db": list(selector.snr_range_db),
            "val_pairs_per_song": VAL_PAIRS_PER_SONG, "index_hop_s": INDEX_HOP_S,
            "selection": f"mean recall@1 at {SELECTION_SNRS} dB", "seed": SEED,
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    run.log(f"run {args.name} on {device_name}: {config['epochs']} epochs x {config['steps_per_epoch']} steps, "
            f"{BATCH_PAIRS} pairs per batch, learning rate {LEARNING_RATE:.1e} -> {FINAL_LEARNING_RATE:.0e}, "
            f"training noise at {snr_range_db[0]:g} to {snr_range_db[1]:g} dB")

    model = FingerprintEncoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, foreach=False)
    last = run_dir / "checkpoints" / "last.pt"
    state = {"epoch": 0, "step": 0, "lr_scale": 1.0, "nan_restarts": 0, "best_score": -1.0, "best_epoch": 0}

    def load_last():
        checkpoint = torch.load(last, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        state.update(checkpoint["state"])
        for name in ("steps.csv", "epochs.csv"):
            run.drop_after(name, state["epoch"])

    def save_last():
        save({"model": to_cpu(model.state_dict()), "optimizer": to_cpu(optimizer.state_dict()), "state": dict(state)},
             last)

    if args.resume:
        load_last()
        run.log(f"resumed after epoch {state['epoch']} (step {state['step']})")
    else:
        save_last()  # epoch 0, so a restart is always possible

    val = validation_data(run.log)
    run.log(f"validation: {val['pair_clean'].shape[0]} batches of pairs, {len(val['index'])} indexed segments, "
            f"{len(val['queries'])} queries")
    run.log("decoding the training songs and noise...")
    selector.preload()

    start_loss = math.log(2 * BATCH_PAIRS - 1)
    epoch = state["epoch"] + 1
    while epoch <= config["epochs"]:
        try:
            rows, train_s, waited = train_epoch(model, optimizer, device, selector, epoch, config, state, run)
        except NonFiniteLoss as error:
            if state["nan_restarts"] >= 1:
                run.decision(epoch, str(error), "second non-finite loss", "run stopped")
                raise Stop(str(error))
            load_last()
            state["lr_scale"] *= 0.5
            state["nan_restarts"] += 1
            run.decision(epoch, str(error), "non-finite loss: reload the last checkpoint, halve the learning rate",
                         f"restarted epoch {epoch} from the checkpoint of epoch {state['epoch']}, "
                         f"learning rate scale {state['lr_scale']}")
            continue
        run.append("steps.csv", rows)

        val_start = time.perf_counter()
        metrics, per_query = validate(model, device, val)
        steps = pd.DataFrame(rows)
        row = {"epoch": epoch, "step": state["step"], "lr_end": steps["lr"].iloc[-1],
               "train_loss": steps["loss"].mean(), "train_pos_sim": steps["pos_sim"].mean(),
               "train_hardest_neg_sim": steps["hardest_neg_sim"].mean(),
               "train_top1_in_batch": steps["top1_in_batch"].mean(), "grad_norm_median": steps["grad_norm"].median(),
               **metrics, "train_s": train_s, "data_wait_s": waited, "val_s": time.perf_counter() - val_start}
        state["epoch"] = epoch
        improved = metrics["selection_score"] > state["best_score"]
        if improved:
            state["best_score"], state["best_epoch"] = metrics["selection_score"], epoch
            save({"model": to_cpu(model.state_dict()), "epoch": epoch, "metrics": metrics},
                 run_dir / "checkpoints" / "best.pt")
            per_query.to_csv(run_dir / "val_queries_best.csv", index=False)
        if epoch % SNAPSHOT_EVERY == 0:
            save({"model": to_cpu(model.state_dict()), "epoch": epoch}, run_dir / "checkpoints" / f"epoch_{epoch:03d}.pt")
        save_last()
        row["best"] = improved
        run.append("epochs.csv", [row])
        run.log(f"epoch {epoch} done in {(train_s + row['val_s']) / 60:.1f} min: train loss {row['train_loss']:.3f}, "
                f"val loss {metrics['val_loss']:.3f}, recall@1 clean/10/5/0 dB "
                + "/".join(f"{metrics[f'recall1_{k}']:.1%}" for k in ("clean", "10dB", "5dB", "0dB"))
                + f"{'  (best)' if improved else ''}")
        draw(run)

        full_length = config["steps_per_epoch"] == full_steps  # not on a shortened smoke test
        if full_length and epoch == STALL_CHECK_EPOCH and row["train_loss"] > STALL_FRACTION * start_loss:
            run.decision(epoch, f"mean training loss {row['train_loss']:.3f} > {STALL_FRACTION} x ln(2N-1) = "
                         f"{STALL_FRACTION * start_loss:.3f}", "the loss must fall in the first epochs",
                         "run stopped: check for a bug before anything else")
            raise Stop("the loss is not falling")
        epoch += 1

    run.log(f"finished: best epoch {state['best_epoch']}, mean recall@1 at 10/5/0 dB {state['best_score']:.1%}")


if __name__ == "__main__":
    try:
        main()
    except Stop as reason:
        print(f"stopped by a safety rule: {reason}", flush=True)
        sys.exit(3)
