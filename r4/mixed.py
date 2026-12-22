"""Combine R1 parent windows with R2 atomic windows without changing episode splits."""

import numpy as np
import samples
import samples_r2 as atoms
from samples import check

NAME = "R4-B-Mix-42"
TASKS = (*samples.TASKS, *atoms.TASKS[1:7])
PROMPTS = (*samples.PROMPTS, *atoms.PROMPTS[1:7])
PERCENT = (12, 18, 15, 25, 10, 3, 6, 3, 5, 3)
QUOTA = dict(zip(TASKS, PERCENT, strict=True))
check(len(set(PROMPTS)) == len(TASKS) == 10 and sum(PERCENT) == 100, "bad mixed tasks")
check(
    atoms.PROMPTS[0] == PROMPTS[0] and atoms.PROMPTS[-1] == PROMPTS[3],
    "shared prompts changed",
)


class Dataset(samples.Dataset):
    tasks = TASKS

    def __init__(self, root, windows, split):
        super().__init__(root, windows, split)
        # Fit once on the original R1 training windows, before atomic duplication.
        if split == "train":
            import r1

            self.stats = r1.fit(self, "A")
        base = self.index
        sub = atoms.relabel(self)
        locked = "".join(
            line
            for line in atoms.LOCK.read_text().splitlines(keepends=True)
            if line.startswith(split + "\t")
        )
        check(atoms.intervals(split, sub) == locked, "R2 window mismatch")
        extra = sub[(sub[:, 2] > 0) & (sub[:, 2] < 7)].copy()
        extra[:, 2] += 3
        self.index = np.concatenate([base, extra])
        self.prompts = dict(enumerate(PROMPTS))
        self.counts = np.bincount(self.index[:, 2], minlength=len(TASKS)).tolist()
        check(min(self.counts) > 0, "empty task pool")
        print(split, dict(zip(TASKS, self.counts, strict=True)))

    def order(self, seed, size):
        check(self.split == "train" and size > 0, "train draws only")
        rng = np.random.default_rng(seed)
        template = np.repeat(np.arange(len(TASKS)), PERCENT)
        tasks = np.concatenate(
            [rng.permutation(template) for _ in range((size + 99) // 100)]
        )[:size]
        out = np.empty(size, dtype=np.int64)
        for k in range(len(TASKS)):
            pool = np.flatnonzero(self.index[:, 2] == k)
            where = np.flatnonzero(tasks == k)
            if len(where):
                out[where] = pool[
                    samples.sequence(len(pool), seed + 100000 * (k + 1), 0, len(where))
                ]
        return out
