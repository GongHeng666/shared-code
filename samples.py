"""R1 v2.1 windows, in CSV order. All offsets are local to the cropped episode."""

import csv
import hashlib
import json
from pathlib import Path
import av
import numpy as np
import pyarrow.parquet as pq

PROMPTS = [
    "Pick up the black seal with both hands and bring its left end above the groove.",
    "Hold the left end, align the right side into the groove, release the right gripper and press the right side down.",
    "Keep the right side pressed, release the left gripper, press the left side down, then withdraw both hands.",
]
PROMPTS.append(" ".join(PROMPTS))
COUNTS = {"train": [61551, 75995, 61059, 64011], "val": [6540, 11048, 8409, 8682]}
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


def sequence(n, seed, offset, size):
    epoch, pos = divmod(offset, n)
    chunks = []
    while size:
        take = min(size, n - pos)
        order = np.random.Generator(np.random.PCG64(seed + epoch)).permutation(n)
        chunks.append(order[pos : pos + take])
        size -= take
        epoch, pos = epoch + 1, 0
    return np.concatenate(chunks)


def state(group, ep, t):
    if group == "B":
        return ep["ee"][t]
    base = ep["base"][t]
    if group == "A":
        return base
    check(group == "C" and np.all(t >= 4), "invalid effort history")
    history = ep["effort"][np.asarray(t)[..., None] + np.arange(-4, 1), :14]
    return np.concatenate([base, history.mean(axis=-2)], axis=-1)


TASKS = ("S1", "S2", "S3", "FULL")


def manifest(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames[0] == "那个split":
            reader.fieldnames[0] = "split"
        rows = list(reader)
    canonical = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    check(
        canonical == "b2f0e004237c22dd0580e68413f228bf08775d0a8a9f37abe018414eabd61372",
        "R1 window content or order changed",
    )
    sources = {s: set() for s in COUNTS}
    for row in rows:
        split = row["split"]
        sources[split].add(row["source"])
        check(
            int(row["stop_exclusive"]) - int(row["start"]) == int(row["count"]) > 0,
            "invalid CSV count",
        )
        check(row["task"] in TASKS, "invalid task")
    check(not sources["train"] & sources["val"], "train/val source leakage")
    for split, expected in COUNTS.items():
        counts = [
            sum(
                int(r["count"])
                for r in rows
                if r["task"] == task and r["split"] == split
            )
            for task in TASKS
        ]
        check(counts == expected, f"{split}: unexpected CSV counts {counts}")
    return rows


def expand(rows, episodes, split):
    blocks = []
    for row in rows:
        check(row["split"] in COUNTS, "invalid split")
        if row["split"] != split:
            continue
        i, start, stop = map(
            int, (row["episode_index"], row["start"], row["stop_exclusive"])
        )
        ep = episodes[i]
        check(
            4 <= start < stop <= len(ep["task"]) - 50,
            f"{split} episode {i}: invalid bounds {start}:{stop}",
        )
        task = int(ep["task"][start])
        check(TASKS.index(row["task"]) == task, f"episode {i}: CSV task mismatch")
        if row.get("task_index", "") != "":
            check(int(row["task_index"]) == task, f"episode {i}: task mismatch")
        span = slice(start - 4, stop + 50)
        check(
            0 <= task < 4 and np.all(ep["task"][span] == task),
            f"episode {i}: stage boundary",
        )
        check(np.all(np.diff(ep["frame"][span]) == 1), f"episode {i}: source gap")
        check(
            np.allclose(np.diff(ep["time"][span]), 1 / 30, atol=0.001),
            f"episode {i}: timestamp gap",
        )
        check(
            np.isfinite(ep["action"][start : stop + 49]).all(), f"episode {i}: action"
        )
        check(
            np.allclose(ep["ee"][start:stop, :16], ep["base"][start:stop]),
            f"episode {i}: EE prefix",
        )
        for end in (23, 30):
            q = ep["ee"][start:stop, end - 4 : end]
            check(
                np.allclose(np.linalg.norm(q, axis=1), 1, atol=0.01)
                and np.all(q[:, -1] >= 0),
                f"episode {i}: quaternion",
            )
        effort = ep["effort"][start - 4 : stop, :14]
        check(
            np.isfinite(effort).all() and np.any(effort != 0, axis=0).all(),
            f"episode {i}: missing effort",
        )
        blocks.append(
            np.column_stack(
                (
                    np.full(stop - start, i),
                    np.arange(start, stop),
                    np.full(stop - start, task),
                )
            )
        )
    index = np.concatenate(blocks)
    check(len(np.unique(index[:, :2], axis=0)) == len(index), "duplicate starts")
    return index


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


class Dataset:
    def __init__(self, root, windows, split):
        self.split = split
        root = Path(root) / f"seal1215_{split}_lerobotv2_1"
        info = json.loads((root / "meta/info.json").read_text())
        check(
            info["fps"] == 30 and info["codebase_version"] == "v2.1",
            "expected v2.1 / 30 Hz",
        )
        tasks = [
            json.loads(line)
            for line in (root / "meta/tasks.jsonl").read_text().splitlines()
        ]
        self.prompts = {int(x["task_index"]): x["task"] for x in tasks}
        check(self.prompts == dict(enumerate(PROMPTS)), "P2 prompt mismatch")
        self.episodes = {}
        self.files = {}
        for i in range(info["total_episodes"]):
            fmt = dict(episode_index=i, episode_chunk=i // info["chunks_size"])
            path = root / info["data_path"].format(**fmt)
            self.files[str(path.relative_to(root))] = digest(path)
            table = pq.read_table(path)

            def col(name, dtype):
                return np.asarray(table[name].to_pylist(), dtype=dtype).reshape(
                    len(table), -1
                )

            check(np.all(col("episode_index", int) == i), f"episode mismatch {i}")
            videos = {
                k: root
                / info["video_path"].format(**fmt, video_key="observation.images." + v)
                for k, v in CAMERAS.items()
            }
            check(all(p.is_file() for p in videos.values()), f"missing camera {i}")
            ep = dict(
                task=col("task_index", int).ravel(),
                frame=col("source_frame_index", int).ravel(),
                time=col("timestamp", float).ravel(),
                base=col("observation.state", np.float32),
                ee=col("observation.state_ee", np.float32),
                effort=col("observation.joints.effort", np.float32),
                action=col("action", np.float32),
                videos=videos,
            )
            check(
                [ep[k].shape[1] for k in ("base", "ee", "action")] == [16, 30, 16]
                and ep["effort"].shape[1] >= 14,
                "invalid dimensions",
            )
            self.episodes[i] = ep
        self.index = expand(manifest(windows), self.episodes, split)
        self.counts = np.bincount(self.index[:, 2], minlength=4).tolist()
        check(
            self.counts == COUNTS[split],
            f"{split}: unexpected task counts {self.counts}",
        )

    def numeric(self, group, indices):
        rows = self.index[indices]
        x = np.empty((len(rows), 16 if group == "A" else 30), np.float32)
        y = np.empty((len(rows), 50, 16), np.float32)
        for i in np.unique(rows[:, 0]):
            mask = rows[:, 0] == i
            t = rows[mask, 1]
            ep = self.episodes[i]
            x[mask] = state(group, ep, t)
            y[mask] = ep["action"][t[:, None] + np.arange(50)]
        return dict(state=x, actions=y)

    def images(self, idx):
        i, t, _ = self.index[idx]
        ep = self.episodes[i]
        return {k: decode(p, ep["time"][t]) for k, p in ep["videos"].items()}
