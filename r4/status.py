"""Read status without allocating GPU memory. Avoid stale ETAs after a crash."""

import fcntl
import json
import os
from pathlib import Path
from statistics import median
import time

root = Path(os.environ["R1_RUNS"]) / "R4-B-Mix-42"
if not (root / "job.lock").exists():
    raise SystemExit(f"No job at {root}")
with (root / "job.lock").open("r") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        running = False
    except BlockingIOError:
        running = True
log = (root / "train.log").read_text().rsplit("launch ", 1)[-1]
steps = sorted(
    int(d.name)
    for d in (root / "checkpoints").glob("[0-9]*")
    if d.name.isnumeric() and (d / "_CHECKPOINT_METADATA").exists()
)
print("job", "active" if running else ("complete" if 20000 in steps else "stopped"))
print("saved", steps)
print("last log", log.strip().splitlines()[-1][:800] if log.strip() else "-")
if (root / "status.json").exists():
    print("last metrics", (root / "status.json").read_text())
rates = []
for line in log.splitlines():
    if line.startswith('{"') and line.endswith("}"):
        row = json.loads(line)
        if "seconds_per_step" in row:
            rates.append(row["seconds_per_step"])
if (
    running
    and len(rates) >= 3
    and time.time() - (root / "train.log").stat().st_mtime < 600
):
    print("Median seconds per step excluding saves", round(median(rates[-25:]), 3))
