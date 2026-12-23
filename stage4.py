"""The fixed R5_1223_94 release: external labels, four tasks, no test sampling."""

from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import zipfile

import jax
import numpy as np
from flax import nnx
from openpi.models import lora
from openpi.shared import nnx_utils

import r1
from r5_data import TASKS, labels, rows
from samples import check, digest

ARCHIVE = "seal_r5_1223_94_lerobotv2_1"
MANIFEST = "121f594626532e63f91ae352ed29431cc4bc0a481280c1dcdd4cad094e9f6716"
COUNTS = {"train": (18, 19, 20, 19), "val": (2, 3, 3, 3), "test": (1, 2, 2, 2)}


def unpack(root: Path, tmp: str):
    manifest = root / "SHA256SUMS"
    check(digest(manifest) == MANIFEST, "expected original R5_1223_94 SHA256SUMS")
    for line in manifest.read_text().splitlines():
        sha, name = line.split()
        check(digest(root / name) == sha, f"wrong R5 package file: {name}")
    with zipfile.ZipFile(root / (ARCHIVE + ".zip")) as z:
        z.extractall(tmp)
    return Path(tmp) / ARCHIVE


def selection(root, archive):
    sources = [
        json.loads(line)
        for line in (archive / "meta/sources.jsonl").read_text().splitlines()
    ]
    table = rows(root / "labels_r5.csv")
    prompts, _ = labels()
    check(len(sources) == len(table) == 94, "expected 94 recordings")
    groups = {}
    counts = Counter()
    by_split = defaultdict(dict)
    for i, (s, r) in enumerate(zip(sources, table, strict=True)):
        task = int(r["task_id"])
        split = r["split"]
        check(
            s["episode_index"] == i == int(r["episode_index"])
            and s["record"] == r["source"]
            and r["version"] == "R5"
            and split in COUNTS
            and 0 <= task < 4
            and r["task"] == TASKS[task]
            and r["prompt"] == prompts[task],
            f"label mismatch {i}",
        )
        check(groups.setdefault(r["group"], split) == split, "group leakage")
        counts[split, task] += 1
        by_split[split][i] = dict(s, kind=r["task"])
    check(len({s["record"] for s in sources}) == 94, "duplicate source")
    for split, expected in COUNTS.items():
        check(
            tuple(counts[split, k] for k in range(4)) == expected,
            f"wrong {split} counts",
        )
    segments = defaultdict(list)
    for row in rows(root / "segments_r5_candidates.csv"):
        i = int(row["episode_index"])
        check(
            0 <= i < 94 and row["source"] == sources[i]["record"],
            "segment source mismatch",
        )
        segments[i].append((int(row["start"]), int(row["stop_exclusive"])))
    print(
        "R5_1223_94: technical QC; using original candidate intervals. 7 test episodes held out."
    )
    return by_split, segments


def configure(cfg):
    check(hasattr(lora, "_adapter_input"), "launch Stage4 via ./stage4.sh")
    model = replace(
        cfg.model,
        action_expert_variant="gemma_300m_lora",
        rtc_training_simulated_delay=None,
    )
    freeze = nnx.Any(
        model.get_freeze_filter(), nnx_utils.PathRegex("PaliGemma/img/(?!head/).*")
    )
    cfg = replace(
        cfg,
        name="R5-Stage4-LoRA-D05-42",
        model=model,
        freeze_filter=freeze,
        lr_schedule=replace(cfg.lr_schedule, warmup_steps=500),
        keep_period=500,
    )
    params = jax.eval_shape(
        lambda k: nnx.state(model.create(k)), jax.random.key(cfg.seed)
    )
    counts = Counter()
    for path, v in r1.leaves(params.filter(cfg.trainable_filter)).items():
        group = "action_lora" if "lora" in path and "_1/" in path else r1.module(path)
        counts[group] += int(np.prod(v.shape))
    check(
        counts
        == dict(
            head=2361344,
            language_lora=27869184,
            action_lora=22118400,
            projections=2165792,
        ),
        f"unexpected trainable parameters: {counts}",
    )
    print("Trainable:", sum(counts.values()), dict(counts))
    return cfg
