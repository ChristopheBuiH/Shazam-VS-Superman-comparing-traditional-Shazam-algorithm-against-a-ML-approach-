"""The retraining plan of 2026-12-09, end to end, and resumable.

    python src/retrain.py            (in .venv-dml, from the repo root)

Runs, in order:
  1. train model A (run3: NT-Xent) on the GPU;
  2. train model C (run3_triplet: semi-hard triplet loss) on the GPU, while test 2 (distractors,
     no timing) runs for model A on the CPU;
  3. test 2 for model C;
  4. evaluate.py on the validation queries and on the harder set, for A then C, alone on the
     machine, so the latency measurements are not disturbed by training.

Shared settings (decisions_handout.md, "Retraining plan"): 100 epochs, training noise -5 to 10 dB,
640 crops per batch (gradient caching, chunks of 128 crops), LAMB, learning rate 1e-4 with cosine
decay to 1e-7, kept epoch by the mean recall@1 at 10, 5, 0, -5 and -10 dB.

Interruptions (by hand with Ctrl+C, or a crash or a reboot): run the same command again. Every
step that has finished is skipped; training resumes after its last completed epoch (at most one
epoch, about 6.5 min, is lost); test 2 resumes at its next chunk of 250 distractor songs; an
interrupted evaluate.py run (a few minutes) starts over.
Progress: results/cnn_runs/retrain.log, results/cnn_runs/<run>/train.log, results/distractors/<run>.log.
"""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
RUNS_DIR = ROOT / "results" / "cnn_runs"
LOG = RUNS_DIR / "retrain.log"
COMMON = ["--epochs", "100", "--snr-min", "-5", "--batch-pairs", "320", "--chunk-pairs", "64",
          "--optimizer", "lamb", "--select-hard"]
MODELS = [("run3", ["--loss", "ntxent"]), ("run3_triplet", ["--loss", "triplet"])]
BACKGROUND_THREADS = 3  # test 2 next to training: leave CPU cores for building the training batches


def log(text):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {text}"
    print(line, flush=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(line + "\n")


def python(*args, **kwargs):
    return [sys.executable, str(SRC / args[0]), *args[1:]]


def training_done(run):
    run_dir = RUNS_DIR / run
    epochs, config = run_dir / "epochs.csv", run_dir / "config.json"
    if not (epochs.exists() and config.exists()):
        return False
    done = pd.read_csv(epochs)["epoch"].max()
    return int(done) >= json.loads(config.read_text())["epochs"]


def train(run, extra):
    if training_done(run):
        log(f"{run}: training already finished, skipped")
        return
    command = python("train.py", run, "--resume") if (RUNS_DIR / run / "config.json").exists() \
        else python("train.py", run, *COMMON, *extra)
    log(f"{run}: training ({'resumed' if '--resume' in command else 'new run'})")
    code = subprocess.run(command, cwd=ROOT).returncode
    if code != 0 or not training_done(run):
        log(f"{run}: training stopped (exit code {code}); fix the cause, then run retrain.py again to resume")
        sys.exit(code or 1)
    log(f"{run}: training finished")


def distractors_done(run):
    return (ROOT / "results" / "distractors" / run / "summary.csv").exists()


def start_distractors(run, threads):
    """Test 2 for one run, in the background; its output goes to results/distractors/<run>.log."""
    if distractors_done(run):
        log(f"{run}: test 2 already done, skipped")
        return None
    out = ROOT / "results" / "distractors"
    out.mkdir(parents=True, exist_ok=True)
    log(f"{run}: test 2 (distractors) started, {threads} CPU threads")
    handle = open(out / f"{run}.log", "a", encoding="utf8")
    return subprocess.Popen(python("distractors.py", "cnn", run, str(threads)), cwd=ROOT, stdout=handle,
                            stderr=subprocess.STDOUT)


def wait(process, run):
    if process is None:
        return
    code = process.wait()
    if code != 0 or not distractors_done(run):
        log(f"{run}: test 2 stopped (exit code {code}); run retrain.py again to resume it")
        sys.exit(code or 1)
    log(f"{run}: test 2 finished")


def evaluate(run, split):
    if (ROOT / "results" / f"cnn_{run}_{split}_system.csv").exists():  # evaluate.py writes it last
        log(f"{run}: evaluate.py {split} already done, skipped")
        return
    log(f"{run}: evaluate.py {split}")
    code = subprocess.run(python("evaluate.py", "cnn", split, run), cwd=ROOT).returncode
    if code != 0:
        log(f"{run}: evaluate.py {split} failed (exit code {code})")
        sys.exit(code)


def keep_awake():
    """On Windows, ask the system not to idle-sleep while this process runs (no setting is
    changed; the request ends with the process). A closed lid or a manual Sleep still sleeps."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    keep_awake()
    log("retrain.py started")
    (a, a_extra), (c, c_extra) = MODELS
    train(a, a_extra)
    background = start_distractors(a, BACKGROUND_THREADS)
    train(c, c_extra)
    wait(background, a)
    wait(start_distractors(c, 6), c)
    for run, _ in MODELS:
        for split in ("val", "val_hard"):
            evaluate(run, split)
    log("retrain.py finished: models A and C trained and evaluated")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("interrupted by hand; run retrain.py again to resume")
        sys.exit(130)
