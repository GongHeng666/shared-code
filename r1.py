"""Single-host R1 training with the pinned OpenPI JAX implementation."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import base_assets
import flax.nnx as nnx
from flax.traverse_util import flatten_dict
import jax
import numpy as np
from openpi import transforms
from openpi.models.model import Observation
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.shared import normalize
from openpi.training import checkpoints, sharding
from openpi.training.config import TrainConfig
from openpi.training.weight_loaders import CheckpointWeightLoader
from scripts import train
from samples import (
    CAMERAS,
    COUNTS,
    Dataset,
    PROMPTS,
    TASKS,
    check,
    digest,
    manifest,
    sequence,
    state,
)


TARGETS = (100, 2000, 10000, 20000, 30000)


def validate_stage(start, stop):
    check(
        stop in TARGETS
        and start < stop
        and (start >= 2000 or stop <= 2000)
        and (start >= 100 or stop == 100),
        f"checkpoint={start}, target={stop}. Follow --to 100 -> --to 2000 -> --to 30000",
    )


def config(group, seed, base, output, steps):
    model = Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m",
        action_horizon=50,
        action_dim=32,
        max_token_len=256,
        rtc_training_simulated_delay=10,
    )
    return TrainConfig(
        name=f"E-{group}-{seed}",
        exp_name="checkpoints",
        model=model,
        weight_loader=CheckpointWeightLoader(str(base)),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        seed=seed,
        batch_size=32,
        num_train_steps=steps,
        fsdp_devices=1,
        num_workers=8,
        log_interval=100,
        save_interval=2000,
        keep_period=2000,
        checkpoint_base_dir=str(output),
        wandb_enabled=False,
    )


def module(path):
    if path.startswith("PaliGemma/img/head/"):
        return "head"
    if path.startswith("PaliGemma/img/"):
        return "vision"
    if path.startswith("PaliGemma/llm/"):
        if "lora" in path:
            return "language_lora"
        return "expert" if "_1" in path else "frozen"
    return "projections"


def leaves(params):
    return flatten_dict(params.to_pure_dict(), sep="/")


def counts(cfg):
    params = jax.eval_shape(
        lambda k: nnx.state(cfg.model.create(k)), jax.random.key(cfg.seed)
    )
    result = Counter()
    for path, v in leaves(params.filter(cfg.trainable_filter)).items():
        result[module(path)] += int(np.prod(v.shape))
    check(
        result
        == dict(
            head=2361344,
            vision=412442352,
            language_lora=27869184,
            expert=427932672,
            projections=2165792,
        ),
        str(result),
    )
    return result


def hashes(params):
    result = {}
    for path, v in sorted(leaves(params).items()):
        h = result.setdefault(module(path), hashlib.sha256())
        h.update(np.asarray(v).view(np.uint8))
    return {k: h.hexdigest() for k, h in result.items()}


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def fit(ds, group):
    check(ds.split == "train", "normalization requires train")
    stats = {k: normalize.RunningStats() for k in ("state", "actions")}
    for start in range(0, len(ds.index), 8192):
        for key, v in ds.numeric(
            group, np.arange(start, min(start + 8192, len(ds.index)))
        ).items():
            stats[key].update(v.astype(np.float64))
    return {k: v.get_statistics() for k, v in stats.items()}


def tokenize(tok, prompt, x):
    # One extra token makes any overflow fatal, including an exact 257-token prompt.
    ids, mask = tok.tokenize(prompt, x)
    check(len(ids) == 257 and not mask[-1], "P2 prompt exceeds 256 tokens")
    return ids[:256].astype(np.int32), mask[:256]


def batch(ds, group, idx, stats, tok, pool):
    def image(i):
        return transforms.ResizeImages(224, 224)({"image": ds.images(i)})["image"]

    frames = pool.map(image, idx)
    data = transforms.Normalize(stats, use_quantiles=True, strict=True)(
        ds.numeric(group, idx)
    )
    tokens = [
        tokenize(tok, ds.prompts[k], x)
        for k, x in zip(ds.index[idx, 2], data["state"], strict=True)
    ]
    data = transforms.PadStatesAndActions(32)(data)
    frames = list(frames)
    obs = Observation.from_dict(
        dict(
            image={k: np.stack([f[k] for f in frames]) for k in CAMERAS},
            image_mask={k: np.ones(len(idx), bool) for k in CAMERAS},
            state=data["state"].astype(np.float32),
            tokenized_prompt=np.stack([p[0] for p in tokens]),
            tokenized_prompt_mask=np.stack([p[1] for p in tokens]),
        )
    )
    return obs, data["actions"].astype(np.float32)


def schedule(ds, seed, size):
    if hasattr(ds, "order"):
        return ds.order(seed, size)
    return sequence(len(ds.index), seed, 0, size)


def audit(ds, group, seed, stats, tok):
    idx = schedule(ds, seed, 32)
    raw = ds.numeric(group, idx)
    i, t, _ = ds.index[idx[0]]
    ep = ds.episodes[i]
    changed = ep["effort"].copy()
    changed[t + 1 : t + 3] += 100
    check(
        np.array_equal(state("C", ep, t), state("C", dict(ep, effort=changed), t)),
        "future effort leakage",
    )
    with ThreadPoolExecutor(8) as pool:
        obs, _ = batch(ds, group, idx, stats, tok, pool)
    # Reproduce the pinned train_step / Pi0.compute_loss RNG sequence for update 1.
    key = jax.random.split(jax.random.key(seed))[0]
    time_key = jax.random.split(jax.random.fold_in(key, 0), 3)[2]
    delays = np.asarray(
        jax.random.randint(jax.random.fold_in(time_key, 1), (32,), 0, 10)
    )
    return dict(
        split=ds.split,
        rows=ds.index[idx].tolist(),
        prompts=[ds.prompts[k] for k in range(len(ds.prompts))],
        rgb_sha256={
            k: hashlib.sha256(v).hexdigest() for k, v in ds.images(idx[0]).items()
        },
        token_lengths=obs.tokenized_prompt_mask.sum(1).tolist(),
        delay=delays.tolist(),
        loss_mask=(np.arange(50) >= delays[:, None]).astype(int).tolist(),
        **{k: v.tolist() for k, v in raw.items()},
    )


def optimize(cfg, ds, group, stats, tok, folder):
    check(
        jax.device_count() == 2 and jax.default_backend() == "gpu",
        "requires two visible GPUs",
    )
    train_key, init_key = jax.random.split(jax.random.key(cfg.seed))
    mesh = sharding.make_mesh(cfg.fsdp_devices)
    data = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS)
    )
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    loader = SimpleNamespace(
        data_config=lambda: SimpleNamespace(norm_stats=stats, asset_id=cfg.name)
    )
    manager, resume = checkpoints.initialize_checkpoint_dir(
        cfg.checkpoint_dir, keep_period=2000, overwrite=False, resume=True
    )
    try:
        start = manager.latest_step() or 0
        stop = cfg.num_train_steps
        validate_stage(start, stop)
        current, layout = train.init_train_state(cfg, init_key, mesh, resume=resume)
        if resume:
            current = checkpoints.restore_state(manager, current, loader)
        check(int(current.step) == start, "optimizer step mismatch")
        update = jax.jit(
            functools.partial(train.train_step, cfg),
            in_shardings=(rep, layout, data),
            out_shardings=(layout, rep),
            donate_argnums=(1,),
        )
        order = schedule(ds, cfg.seed, stop * 32).reshape(-1, 32)
        tasks = getattr(ds, "tasks", TASKS)
        before = hashes(current.params) if start == 0 else None
        metrics = []
        lengths = Counter()
        with (
            ThreadPoolExecutor(cfg.num_workers) as pool,
            ThreadPoolExecutor(1) as prefetch,
        ):

            def prepare(step):
                return batch(ds, group, order[step], stats, tok, pool)

            pending = prefetch.submit(prepare, start)
            clock = time.monotonic()
            for step in range(start, stop):
                inputs = pending.result()
                done = step + 1
                if done < stop:
                    pending = prefetch.submit(prepare, done)
                for task, n in zip(
                    ds.index[order[step], 2],
                    inputs[0].tokenized_prompt_mask.sum(1),
                    strict=True,
                ):
                    lengths[tasks[task]] = max(lengths[tasks[task]], int(n))
                with sharding.set_mesh(mesh):
                    current, info = update(
                        train_key, current, jax.device_put(inputs, data)
                    )
                metrics.append(info)
                if done in (1, 100):
                    after = hashes(current.params)
                    changed = {k: after[k] != before[k] for k in before}
                    write(
                        folder / f"weights-{done}.json",
                        dict(before=before, after=after, changed=changed),
                    )
                    check(
                        not changed.pop("frozen")
                        and (done == 1 or all(changed.values())),
                        "weight audit failed",
                    )
                if done % 100 == 0:
                    summary = {
                        k: float(np.mean([np.asarray(m[k]) for m in metrics]))
                        for k in info
                    }
                    check(
                        np.isfinite(list(summary.values())).all()
                        and summary["grad_norm"] > 0,
                        "invalid gradients or loss",
                    )
                    summary.update(
                        step=done,
                        samples_per_second=3200 / (time.monotonic() - clock),
                        task_counts=np.bincount(
                            ds.index[order[:done].ravel(), 2], minlength=len(tasks)
                        ).tolist(),
                        max_tokens_last100=dict(lengths),
                        truncated=0,
                    )
                    print(json.dumps(summary))
                    with (folder / "metrics.jsonl").open("a") as f:
                        print(json.dumps(summary), file=f)
                    metrics.clear()
                    lengths.clear()
                    clock = time.monotonic()
                if done % 2000 == 0 or done == stop:
                    checkpoints.save_state(manager, current, loader, done)
                    manager.wait_until_finished()
                    check(manager.latest_step() == done, "checkpoint incomplete")
    finally:
        manager.close()


def compatible_identity(previous, current):
    # Release 835fdde used the same optimizer and 30k schedule, with a 10k CLI cap.
    legacy = {
        "r1.py": "98e9b4ae5db5ef1ce2bc8c01b887bc3ae65f282ad863c253ff238e575367a93f",
        "samples.py": "0580b829d2be9457fc0bb2781d129160292de44503fcba075981aaca045a5969",
        "run.sh": "d2e91ffaf953d73ecccdcea04cd777dc9e954122e11fba534185f6e1ef42e7cc",
    }
    prior = dict(
        legacy,
        **{
            "r1.py": "52ee5e2db5b10307201c7bead256aaa8577a426a97fa553b20b2f1f6d4738599",
            "base_assets.py": "3a590c7492302a74e2cd14fba4f363f9975728d2af6b33bf04179bd76a5e3dbb",
            "base.lock": "24e18bf539b744e7f3493ca1d343e6e284d7114211ffb54a7245bef6808efdb4",
        },
    )
    return previous == current or (
        current.get("name", "").startswith("E-")
        and previous.get("code") in (legacy, prior)
        and dict(current["code"], **{"r1.py": prior["r1.py"]}) == prior
        and dict(previous, code=current["code"]) == current
    )


def revision(root):
    return subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True
    ).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["inspect", "check", "train"])
    parser.add_argument("group", choices=list("ABC"), nargs="?")
    parser.add_argument("--seed", type=int, choices=[42, 7], default=42)
    parser.add_argument("--to", type=int, choices=TARGETS, default=30000)
    parser.add_argument("--r2", action="store_true")
    args = parser.parse_args()
    if not args.group and args.mode != "inspect":
        parser.error("select A/B/C")
    group = args.group or "A"
    windows = Path(os.getenv("R1_WINDOWS", "../00_R1_windows.csv"))
    rows = manifest(windows)
    output = Path(os.getenv("R1_RUNS", "runs")).resolve()
    base, token_path = base_assets.paths()
    base_assets.verify(token_path, base_assets.LOCK["tokenizer"])
    cfg = config(group, args.seed, base, output, args.to)
    dataset, prompts = Dataset, PROMPTS
    files = ["r1.py", "samples.py", "run.sh", "base_assets.py", "base.lock"]
    if args.r2:
        import samples_r2

        dataset, prompts = samples_r2.Dataset, samples_r2.PROMPTS
        cfg = replace(cfg, name=f"R2-{group}-{args.seed}")
        files.extend(["samples_r2.py", "r2.toml", "r2_windows.tsv"])
        print(
            cfg.name,
            "sampling %",
            dict(zip(samples_r2.TASKS, samples_r2.WEIGHTS, strict=True)),
        )
    n = counts(cfg)
    tok = PaligemmaTokenizer(257)
    stress = {
        dim: [int(tokenize(tok, p, np.ones(dim))[1].sum()) for p in prompts]
        for dim in (16, 30, 32)
    }
    print(
        dict(
            windows=len(rows),
            counts=COUNTS if not args.r2 else "R2: run check for verified counts",
            trainable=n,
            total=sum(n.values()),
            stress=stress,
        )
    )
    if args.mode == "inspect":
        return
    base_hashes = base_assets.prepare()
    root = Path(os.environ["HF_LEROBOT_HOME"])
    ds = dataset(root, windows, "train")
    if args.mode == "check":
        val = dataset(root, windows, "val")
        print("val", val.counts)
        for task in range(len(prompts)):
            val.images(np.flatnonzero(val.index[:, 2] == task)[0])
    folder = output / cfg.name
    folder.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stats = fit(ds, group)
        first = audit(ds, group, args.seed, stats, tok)
        print("Checking dataset SHA256")
        identity = dict(
            name=cfg.name,
            seed=args.seed,
            group=group,
            model=asdict(cfg.model),
            optimizer=asdict(cfg.optimizer),
            schedule=asdict(cfg.lr_schedule),
            trainable=n,
            batch=32,
            fsdp=1,
            ema=None,
            workers=8,
            save_interval=2000,
            log_interval=100,
            windows=digest(windows),
            parquet=ds.files,
            counts=ds.counts,
            videos={
                str(p.relative_to(root)): digest(p)
                for ep in ds.episodes.values()
                for p in ep["videos"].values()
            },
            base=base_hashes,
            tokenizer=hashlib.sha256(
                tok._tokenizer.serialized_model_proto()
            ).hexdigest(),
            upstream=revision("openpi-base"),
            lock=digest("openpi-base/uv.lock"),
            code={p: digest(p) for p in files},
            norm=hashlib.sha256(normalize.serialize_json(stats).encode()).hexdigest(),
        )
        for filename, value in [("identity.json", identity), ("first32.json", first)]:
            path = folder / filename
            if path.exists():
                previous = json.loads(path.read_text())
                if (
                    filename == "identity.json"
                    and previous != value
                    and compatible_identity(previous, value)
                ):
                    version = (
                        "28c25ac" if "base.lock" in previous["code"] else "835fdde"
                    )
                    write(folder / f"identity-{version}.json", previous)
                    write(path, value)
                else:
                    check(
                        previous == value,
                        f"{filename} changed. Check data and code before resuming.",
                    )
            else:
                write(path, value)
        normalize.save(folder, stats)
        write(
            folder / f"{args.mode}-{args.to}.json",
            dict(
                target=args.to,
                base=str(base),
                root=str(root),
                revision=revision("."),
                dirty=subprocess.check_output(
                    ["git", "status", "--porcelain"], text=True
                ),
                devices=[d.device_kind for d in jax.devices()],
                jax=jax.__version__,
                driver=subprocess.getoutput(
                    "nvidia-smi --query-gpu=name,driver_version --format=csv"
                ),
            ),
        )
        print("Audit files:", folder)
        if args.mode == "train":
            optimize(cfg, ds, group, stats, tok, folder)


if __name__ == "__main__":
    main()
