"""Structural checks only. Use serve --smoke-test for numerical inference."""

from pathlib import Path
import sys
import os
import json

step = int(sys.argv[1])
ck = Path(os.environ["R1_RUNS"]) / "R4-B-Mix-42/checkpoints" / str(step)


def paths(part):
    folder = ck / part
    assert (folder / "manifest.ocdbt").is_file()
    tree = json.loads((folder / "_METADATA").read_text())["tree_metadata"]
    return {tuple(k["key"] for k in v["key_metadata"]) for v in tree.values()}


assert (ck / "_CHECKPOINT_METADATA").is_file()
params = paths("params")
assert {p[1] for p in params if len(p) > 1} >= {
    "PaliGemma",
    "action_in_proj",
    "action_out_proj",
    "wrist",
}
assert {p[2] for p in params if p[:2] == ("params", "wrist")} == {
    "gate",
    "row",
    "col",
    "cam",
    "pos",
    "time",
    "qnorm",
    "norm",
    "proj",
    "query",
    "kv",
    "out",
}
assert any("wrist" in p for p in paths("train_state"))
stats = json.loads((ck / "assets/R4-B-Mix-42/norm_stats.json").read_text())[
    "norm_stats"
]
assert all(
    len(stats[k][v]) == 16
    for k in ("state", "actions")
    for v in ("mean", "std", "q01", "q99")
)
print("PASS checkpoint structure", ck)
