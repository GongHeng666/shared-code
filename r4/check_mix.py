import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import r1
import mixed
from runtime import check_gpu

root = Path(os.environ["HF_LEROBOT_HOME"])
windows = Path(os.environ["R1_WINDOWS"])
check_gpu()
tok = r1.PaligemmaTokenizer(257)
for split in ["train", "val"]:
    ds = mixed.Dataset(root, windows, split)
    if split == "train":
        train = ds
        stats = ds.stats
        assert len(stats["state"].mean) == len(stats["actions"].mean) == 16
    for p in mixed.PROMPTS:
        for s in (np.ones(16), -np.ones(16) * 2, np.array([])):
            r1.tokenize(tok, p, s)
    idx = [np.flatnonzero(ds.index[:, 2] == k)[0] for k in range(10)]
    with ThreadPoolExecutor(5) as pool:
        obs, act = r1.batch(ds, "A", np.array(idx), stats, tok, pool)
    assert act.shape == (10, 50, 32) and np.isfinite(act).all()
    assert len(set(map(tuple, obs.tokenized_prompt))) == 10
    print(split, "prompt lengths", obs.tokenized_prompt_mask.sum(1))
ds = train
order = ds.order(42, 20000 * 24)
assert np.array_equal(order[:4867], ds.order(42, 4867))
counts = np.bincount(ds.index[order, 2])
assert np.array_equal(counts, np.array(mixed.PERCENT) * 4800)
print("PASS", dict(zip(mixed.TASKS, counts.tolist())))
