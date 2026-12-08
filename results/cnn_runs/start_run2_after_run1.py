"""Wait for run1 to finish, then start run2 (approved 2026-12-06).

run2 = run1's protocol with harder training noise (-5 to 10 dB instead of
0 to 10 dB) and 50 epochs instead of 60, so that it ends before noon.

run2 starts only if run1's train.log says "finished:". If the log stops
growing for 15 minutes without that line (crash or safety stop), nothing is
started: run1 should be looked at first.
"""
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOG = REPO / "results" / "cnn_runs" / "run1" / "train.log"
STALE_S = 15 * 60
COMMAND = [sys.executable, "-u", "-W", "ignore", "src/train.py", "run2", "--epochs", "50", "--snr-min", "-5"]


def say(text):
    print(f"{datetime.now():%H:%M:%S}  {text}", flush=True)


say(f"waiting for run1 to finish ({LOG})")
while True:
    if "finished:" in LOG.read_text(encoding="utf8", errors="replace"):
        break
    if time.time() - LOG.stat().st_mtime > STALE_S:
        say("run1's log has not changed for 15 min and run1 did not finish: run2 NOT started")
        sys.exit(1)
    time.sleep(30)

time.sleep(20)  # let run1's process release the GPU
say("run1 finished, starting: " + " ".join(COMMAND[1:]))
sys.exit(subprocess.run(COMMAND, cwd=REPO).returncode)
