"""R5: one primary label per recording, an explicit allowlist of clean frames."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
TASKS = ("FULL", "S1", "S2", "S3")
H = 50


CAMERAS = dict(
    base_0_rgb="cam_high",
    left_wrist_0_rgb="cam_left_wrist",
    right_wrist_0_rgb="cam_right_wrist",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decode(path, timestamp):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        video.seek(
            int(timestamp / float(stream.time_base)), stream=stream, backward=True
        )
        for frame in video.decode(stream):
            delta = frame.time - timestamp
            if abs(delta) < 1 / 60:
                rgb = frame.to_ndarray(format="rgb24")
                check(rgb.shape == (480, 640, 3), f"unexpected resolution {path}")
                return rgb
            if delta > 0:
                break
    raise ValueError(f"missing frame {path} at {timestamp}")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def labels():
    prompts = rows(HERE / "prompts_r5.csv")
    check(
        [(int(r["task_id"]), r["task"]) for r in prompts] == list(enumerate(TASKS)),
        "R5 task order",
    )
    texts = [r["prompt"].strip() for r in prompts]
    check(len(set(texts)) == 4 and all(texts), "R5 prompts")
    return texts, np.array([0.4, 0.15, 0.25, 0.2])


def starts(intervals, clock, missing):
    prev = 0
    parts = []
    for a, b in sorted(intervals):
        check(prev <= a < b <= len(clock), f"overlap or invalid interval [{a},{b})")
        check(not any(a <= i < b for i in missing), f"missing image inside [{a},{b})")
        check(np.all(np.diff(clock[a:b]) == 1), "source frame gap in approved segment")
        # Four past effort frames and the next-state target for action[t+49].
        parts.append(np.arange(a + 4, b - H, dtype=np.int64))
        prev = b
    check(any(len(p) for p in parts), "no complete H50 window; review or recollect")
    return np.concatenate(parts)


class R5Dataset:
    tasks = TASKS

    def __init__(self, root, split, selection):
        self.split = split
        check(split in ("train", "val"), "test is held out")
        self.prompts, self.weights = labels()
        self.files = {}
        self.episodes = {}
        self.signatures = set()
        self.records = set()
        self.pools = defaultdict(list)
        meta = root / "meta"
        info = json.loads((meta / "info.json").read_text())
        check(
            info["codebase_version"] == "v2.1" and info["fps"] == 30,
            "expected LeRobot v2.1 30Hz",
        )
        selected, intervals = selection
        check(
            sum(map(len, selected.values())) == info["total_episodes"] == 94,
            "source count",
        )
        sources = selected[split]
        index = []
        offset = 0
        for i, s in sources.items():
            record = s["record"]
            check(
                s["episode_index"] == i
                and record.strip()
                and record not in self.records,
                f"invalid source {i}",
            )
            self.records.add(record)
            task = TASKS.index(s["kind"])
            path = root / info["data_path"].format(
                episode_chunk=i // info["chunks_size"], episode_index=i
            )
            table = pq.read_table(
                path,
                columns=[
                    "episode_index",
                    "frame_index",
                    "timestamp",
                    "source_frame_index",
                    "observation.state",
                    "action",
                ],
            )
            n = len(table)
            check(
                np.all(table["episode_index"].to_numpy() == i)
                and np.array_equal(table["frame_index"].to_numpy(), np.arange(n)),
                f"frame index {i}",
            )
            times = table["timestamp"].to_numpy()
            check(
                np.allclose(times, np.arange(n) / 30, rtol=0, atol=1e-5),
                f"timestamp {i}",
            )
            points = starts(
                intervals[i],
                table["source_frame_index"].to_numpy(),
                {int(g[0]) for g in s["missing_images"]},
            )
            videos = {
                k: root
                / info["video_path"].format(
                    episode_chunk=i // info["chunks_size"],
                    video_key="observation.images." + cam,
                    episode_index=i,
                )
                for k, cam in CAMERAS.items()
            }
            base, action = [
                np.stack(table[k].to_numpy()).astype(np.float32)
                for k in ("observation.state", "action")
            ]
            check(
                all(
                    x.shape == (n, 16) and np.isfinite(x).all() for x in (base, action)
                ),
                f"16D values {i}",
            )
            self.signatures.add(
                hashlib.sha256(base.tobytes() + action.tobytes()).hexdigest()
            )
            self.episodes[i] = dict(base=base, action=action, videos=videos, time=times)
            self.pools[task].append((offset, offset + len(points)))
            offset += len(points)
            index.append(
                np.column_stack(
                    (np.full_like(points, i), points, np.full_like(points, task))
                )
            )
            for file in (path, *videos.values()):
                self.files[str(file.relative_to(root))] = digest(file)
        for name in ("info.json", "sources.jsonl"):
            self.files[name] = digest(meta / name)
        check(len(self.signatures) == len(sources), "duplicate state/action sequences")
        self.index = np.concatenate(index)
        self.counts = Counter(TASKS[k] for k in self.index[:, 2])

    def numeric(self, indices):
        rows = self.index[indices]
        x = np.empty((len(rows), 16), np.float32)
        y = np.empty((len(rows), 50, 16), np.float32)
        for i in np.unique(rows[:, 0]):
            mask = rows[:, 0] == i
            t = rows[mask, 1]
            ep = self.episodes[i]
            x[mask] = ep["base"][t]
            y[mask] = ep["action"][t[:, None] + np.arange(50)]
        return dict(state=x, actions=y)

    def images(self, idx):
        i, t, _ = self.index[idx]
        ep = self.episodes[i]
        return {k: decode(p, ep["time"][t]) for k, p in ep["videos"].items()}

    def order(self, seed, size):
        check(self.split == "train", "cannot train on val")
        # One row of draws per example: longer runs preserve the exact resume prefix.
        u = np.random.default_rng(seed).random((size, 3))
        tasks = np.searchsorted(self.weights.cumsum(), u[:, 0], side="right")
        out = np.empty(size, dtype=np.int64)
        for k, pool in self.pools.items():
            mask = tasks == k
            lo, hi = np.array(pool)[(u[mask, 1] * len(pool)).astype(int)].T
            out[mask] = lo + (u[mask, 2] * (hi - lo)).astype(int)
        return out


def validate_pair(train, val):
    check(
        not train.records & val.records and not train.signatures & val.signatures,
        "train/val leakage",
    )
    actual = [{k: len(v) for k, v in d.pools.items()} for d in (train, val)]
    check(
        actual == [dict(enumerate(n)) for n in ((18, 19, 20, 19), (2, 3, 3, 3))],
        "Stage4 split mismatch",
    )
