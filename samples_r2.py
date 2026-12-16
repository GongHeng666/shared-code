"""Reproducible P3 labels over the immutable, validated R1 timebase."""

import argparse
from collections import Counter
import os
from pathlib import Path
import tomllib

import numpy as np

import samples
from samples import check

HERE = Path(__file__).resolve().parent
LOCK = HERE / "r2_windows.tsv"
CONFIG = tomllib.loads((HERE / "r2.toml").read_text())
TASKS = CONFIG["tasks"]
PROMPTS = CONFIG["prompts"]
WEIGHTS = CONFIG["percent"]
check(
    TASKS == ["S1", "S2.1", "S2.2", "S2.3", "S3.1", "S3.2", "S3.3", "FULL"],
    "P3 task order",
)
check(len(PROMPTS) == len(WEIGHTS) == 8 and all(PROMPTS), "P3 config")
check(
    sum(WEIGHTS) == 100 and all(type(w) is int and w > 0 for w in WEIGHTS),
    "invalid quotas",
)
H, OVERLAP = 50, 15


def stage_labels(ep, parent, start, stop):
    """Return one label per potential start; -1 excludes uncertain/straddling chunks."""
    labels = np.full(stop - start, -1, dtype=int)
    if parent in (0, 3):
        labels[:] = 0 if parent == 0 else 7
        return labels, "unchanged"
    actions = ep["action"][start:stop]
    opened = actions[:, 15 if parent == 1 else 7] > 0.5
    edges = np.flatnonzero(opened)
    if parent == 1 and np.any(actions[:, 7] > 0.5):
        return labels, "left_open_in_S2"
    if not len(edges):
        return labels, "no_open"
    e = int(edges[0])
    if e < 5 or e + 5 > len(opened) or not opened[e : e + 5].all():
        return labels, "unstable_first_open"
    if parent == 2 and np.any(actions[e : e + 5, 15] > 0.5):
        return labels, "both_open_at_left_release"
    t = np.arange(len(labels))
    if parent == 1:
        labels[t + H <= e] = 1
    # Require the first edge in the unbroken release window. No later retries as positives.
    close = np.flatnonzero(~opened[e:])
    end_open = e + int(close[0]) if len(close) else stop - start
    release = (t >= e - OVERLAP) & (t < e) & (t + H <= end_open)
    labels[release] = 2 if parent == 1 else 4
    # Closing again is a proxy for changing to a pressing pose, not proof of contact.
    closed = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(~opened, 5).all(1))
    closed = closed[closed > e]
    press = int(closed[0]) if len(closed) else len(labels)
    if parent == 1:
        labels[t >= press] = 3
    else:
        ee = ep["ee"][start:stop]
        work = np.flatnonzero(np.minimum(ee[:, 16], ee[:, 23]) > 0.5)
        if not len(work) or work[-1] < e + H:
            return labels, "uncertain_exit"
        exit_at = int(work[-1]) + 1
        labels[(t >= press) & (t + H <= exit_at)] = 5
        labels[t >= exit_at - OVERLAP] = 6
    return labels, "candidate" if release.any() else "short_open"


def relabel(dataset):
    result = np.full(len(dataset.index), -1, dtype=int)
    audit = Counter()
    for i, ep in dataset.episodes.items():
        rows = np.flatnonzero(dataset.index[:, 0] == i)
        for parent in np.unique(ep["task"]):
            frames = np.flatnonzero(ep["task"] == parent)
            a, b = int(frames[0]), int(frames[-1]) + 1
            check(b - a == len(frames), f"noncontiguous stage: episode {i}")
            labels, status = stage_labels(ep, parent, a, b)
            audit[status] += 1
            pos = rows[dataset.index[rows, 2] == parent]
            result[pos] = labels[dataset.index[pos, 1] - a]
    index = dataset.index[result >= 0].copy()
    index[:, 2] = result[result >= 0]
    print(
        dataset.split,
        "excluded starts",
        int((result < 0).sum()),
        "stage diagnostics",
        dict(audit),
    )
    return index


def intervals(split, index):
    cuts = np.flatnonzero(np.any(np.diff(index, axis=0) != [0, 1, 0], axis=1)) + 1
    return "".join(
        f"{split}\t{block[0, 0]}\t{TASKS[block[0, 2]]}\t{block[0, 1]}\t{block[-1, 1] + 1}\n"
        for block in np.split(index, cuts)
    )


HEADER = "split\tepisode_index\ttask\tstart\tstop_exclusive\n"


class Dataset(samples.Dataset):
    tasks = TASKS

    def __init__(self, root, windows, split, *, verify=True):
        super().__init__(root, windows, split)
        self.index = relabel(self)
        self.prompts = dict(enumerate(PROMPTS))
        self.counts = np.bincount(self.index[:, 2], minlength=len(TASKS)).tolist()
        check(min(self.counts) > 0, f"{split}: missing P3 task {self.counts}")
        self.ranges = intervals(split, self.index)
        if verify:
            lines = LOCK.read_text().splitlines(keepends=True)
            expected = "".join(line for line in lines if line.startswith(split + "\t"))
            check(
                lines[0] == HEADER and expected == self.ranges,
                f"{split}: R2 index mismatch",
            )
        print(split, "P3", dict(zip(TASKS, self.counts, strict=True)))

    def order(self, seed, size):
        check(self.split == "train" and size > 0, "weighted sampling is train-only")
        # Fixed 100-draw blocks and independent RNG streams make every resume prefix identical.
        rng = np.random.default_rng(seed)
        template = np.repeat(np.arange(len(TASKS)), WEIGHTS)
        tasks = np.concatenate(
            [rng.permutation(template) for _ in range((size + 99) // 100)]
        )[:size]
        order = np.empty(size, dtype=np.int64)
        for task in range(len(TASKS)):
            pool = np.flatnonzero(self.index[:, 2] == task)
            positions = np.flatnonzero(tasks == task)
            if len(positions):
                indices = samples.sequence(
                    len(pool), seed + 100000 * (task + 1), 0, len(positions)
                )
                order[positions] = pool[indices]
        return order


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = os.environ["HF_LEROBOT_HOME"]
    windows = os.environ["R1_WINDOWS"]
    content = HEADER + "".join(
        Dataset(root, windows, s, verify=False).ranges for s in ("train", "val")
    )
    args.output.write_text(content)
    print(args.output, samples.digest(args.output))
