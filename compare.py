"""Compare preflight directories without needing the training environment."""

import json
from pathlib import Path
import sys


def load(path):
    return tuple(
        json.loads((Path(path) / name).read_text())
        for name in ("identity.json", "first32.json", "norm_stats.json")
    )


def compare(reference, candidate):
    left, right = load(reference), load(candidate)
    for n, keys in enumerate((("name", "group", "norm"), ("state", "token_lengths"))):
        for key in left[n]:
            if key not in keys and left[n][key] != right[n][key]:
                raise ValueError(f"{candidate}: mismatch in {key}")
    for a, b in zip(left[1]["state"], right[1]["state"], strict=True):
        if a[:16] != b[:16]:
            raise ValueError(f"{candidate}: raw input mismatch")
    x, y = (v[2]["norm_stats"] for v in (left, right))
    if x["actions"] != y["actions"] or any(
        x["state"][k][:16] != y["state"][k][:16] for k in ("q01", "q99")
    ):
        raise ValueError(f"{candidate}: normalization mismatch")
    print(
        f"{candidate}: common data, model settings, first batch and normalization agree"
    )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("python3 compare.py RUN_A RUN_B [RUN_C]")
    for candidate in sys.argv[2:]:
        compare(sys.argv[1], candidate)
