"""R5: one primary label per recording, an explicit allowlist of clean frames."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from samples import CAMERAS, Dataset, check, digest

HERE = Path(__file__).resolve().parent
TASKS = ("FULL", "S1", "S2", "S3", "S2.1", "S2.2", "S2.3", "S3.1", "S3.2", "S3.3")
H = 50


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def labels():
    prompts = rows(HERE / "prompts_r5.csv")
    quotas = rows(HERE / "collection_r5.csv")
    for table in (prompts, quotas):
        check(
            [(int(r["task_id"]), r["task"]) for r in table] == list(enumerate(TASKS)),
            "R5 task order",
        )
    texts = [r["prompt"].strip() for r in prompts]
    check(len(set(texts)) == 10 and all(texts), "R5 prompts")
    weights = np.array([int(r["train_percent"]) for r in quotas])
    check(weights.sum() == 100 and weights.min() > 0, "R5 weights")
    return texts, weights / 100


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


class R5Dataset(Dataset):
    tasks = TASKS

    def __init__(self, root, split, mode, *, selection=None):
        self.split = split
        self.prompts, weights = labels()
        self.weights = weights if mode == "mix" else np.array([1.0])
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
        sources = [
            json.loads(s) for s in (meta / "sources.jsonl").read_text().splitlines()
        ]
        check(len(sources) == info["total_episodes"] and sources, "source count")
        external = mode == "stage4"
        if external:
            self.weights = np.array([0.40, 0.15, 0.25, 0.20])
            selected, intervals = selection
            sources = selected[split]
        else:
            intervals = defaultdict(list)
        for r in [] if external else rows(meta / "segments_r5.csv"):
            i = int(r["episode_index"])
            check(0 <= i < len(sources), "unknown episode")
            s = sources[i]
            check(
                r["split"] == split
                and r["source"] == s["record"]
                and r["task"] == s["kind"],
                f"incorrect source, task or split: {r}",
            )
            check(
                r["version"] == "R5" and r["approved"] == "1",
                "expected approved R5 segments",
            )
            intervals[i].append((int(r["start"]), int(r["stop_exclusive"])))
        index = []
        offset = 0
        for i, s in sources.items() if external else enumerate(sources):
            record = s["record"]
            check(
                s["episode_index"] == i
                and record.strip()
                and record not in self.records,
                f"invalid source {i}",
            )
            self.records.add(record)
            task = TASKS.index(s["kind"])
            check(task < len(self.weights), "full20 accepts FULL only")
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
        for name in (
            ("info.json", "sources.jsonl")
            if external
            else ("info.json", "sources.jsonl", "segments_r5.csv")
        ):
            self.files[name] = digest(meta / name)
        check(len(self.signatures) == len(sources), "duplicate state/action sequences")
        self.index = np.concatenate(index)
        self.counts = Counter(TASKS[k] for k in self.index[:, 2])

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


def validate_pair(train, val, mode):
    check(
        not train.records & val.records and not train.signatures & val.signatures,
        "train/val leakage",
    )
    actual = [[len(d.pools.get(i, ())) for i in range(10)] for d in (train, val)]
    if mode == "stage4":
        check(
            actual
            == [[18, 19, 20, 19, 0, 0, 0, 0, 0, 0], [2, 3, 3, 3, 0, 0, 0, 0, 0, 0]],
            "Stage4 split mismatch",
        )
    elif mode == "full20":
        check(
            [x[0] for x in actual] == [18, 2] and not any(sum(x[1:]) for x in actual),
            "expected 18/2 FULL",
        )
    else:
        quotas = rows(HERE / "collection_r5.csv")
        check(
            any(
                all(
                    int(r[key]) == actual[0][i] + actual[1][i] == 10 * actual[1][i]
                    for i, r in enumerate(quotas)
                )
                for key in ("base_count", "extended_count")
            ),
            "mix requires 170 or 180 recordings, 10% held out per task",
        )
