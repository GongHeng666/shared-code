"""The fixed R5_1223_94 release: external labels, four tasks, no test sampling."""

import json
import zipfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import runtime
from flax import nnx
from openpi.models import lora
from openpi.models.pi0_config import Pi0Config
from openpi.shared import nnx_utils
from openpi.training.config import TrainConfig
from openpi.training.weight_loaders import CheckpointWeightLoader
from r5_data import TASKS, check, digest, labels, rows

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


def configure(base, output, steps, batch):
    check(hasattr(lora, "_adapter_input"), "launch Stage4 via ./run.sh")
    model = Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_horizon=50,
        action_dim=32,
        max_token_len=256,
        action_expert_variant="gemma_300m_lora",
        rtc_training_simulated_delay=None,
    )
    freeze = nnx.Any(
        model.get_freeze_filter(), nnx_utils.PathRegex("PaliGemma/img/(?!head/).*")
    )
    cfg = TrainConfig(
        exp_name="checkpoints",
        weight_loader=CheckpointWeightLoader(str(base)),
        ema_decay=None,
        seed=42,
        batch_size=batch,
        num_train_steps=steps,
        fsdp_devices=1,
        num_workers=8,
        log_interval=100,
        save_interval=2000,
        checkpoint_base_dir=str(output),
        wandb_enabled=False,
        name="R5-Stage4-LoRA-D05-42",
        model=model,
        freeze_filter=freeze,
        keep_period=500,
    )
    cfg = replace(cfg, lr_schedule=replace(cfg.lr_schedule, warmup_steps=500))
    params = jax.eval_shape(
        lambda k: nnx.state(model.create(k)), jax.random.key(cfg.seed)
    )
    counts = Counter()
    for path, v in runtime.leaves(params.filter(cfg.trainable_filter)).items():
        group = (
            "action_lora" if "lora" in path and "_1/" in path else runtime.module(path)
        )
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
