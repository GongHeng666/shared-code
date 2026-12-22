import time
import json
import os
import functools
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import jax
import numpy as np
import r1
import optimizer
import wrist
import mixed
from r1 import sharding, checkpoints
from samples import check

import argparse
import base_assets
from runtime import BATCH, STEPS, SAVES, check_gpu

parser = argparse.ArgumentParser()
parser.add_argument("--to", type=int, choices=SAVES, default=STEPS)
target = parser.parse_args().to
check_gpu()
base_assets.prepare()

runs = Path(os.environ["R1_RUNS"])
cfg = replace(
    r1.config("A", 42, Path(os.environ["R1_BASE"]), runs, 20000),
    name=mixed.NAME,
    batch_size=BATCH,
)
folder = runs / cfg.name
print(jax.devices(), cfg.checkpoint_dir)
ds = mixed.Dataset(
    Path(os.environ["HF_LEROBOT_HOME"]), Path(os.environ["R1_WINDOWS"]), "train"
)
stats = ds.stats
assert len(stats["state"].mean) == len(stats["actions"].mean) == 16
tok = r1.PaligemmaTokenizer(257)
train_key, init_key = jax.random.split(jax.random.key(cfg.seed))
mesh = sharding.make_mesh(1)
data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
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
    if start >= target:
        print("Already at or beyond requested step", start, target)
        raise SystemExit(0)
    print("init", start, stop)
    current, layout = optimizer.init_train_state(cfg, init_key, mesh, resume=resume)
    if resume:
        current = checkpoints.restore_state(manager, current, loader)
    assert int(current.step) == start
    print("restored step", start, time.ctime())
    metric_file = folder / "metrics.jsonl"
    if resume and metric_file.exists():
        previous = [
            json.loads(line)
            for line in metric_file.read_text().splitlines()
            if line.strip()
        ]
        kept = [r for r in previous if r["step"] <= start]
        if len(kept) < len(previous):
            snapshot = folder / f"rollback-{time.time_ns()}.jsonl"
            snapshot.write_bytes(metric_file.read_bytes())
            tmp = metric_file.with_suffix(".new")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in kept))
            tmp.replace(metric_file)
            if kept:
                r1.write(folder / "status.json", kept[-1])
    last_saved = start
    counts = {}
    for path, v in r1.leaves(current.params.filter(cfg.trainable_filter)).items():
        key = "wrist" if path.startswith("wrist/") else r1.module(path)
        counts[key] = counts.get(key, 0) + int(np.prod(v.shape))
    print("trainable", counts)
    assert counts["wrist"] > 0 and sum(counts.values()) - counts["wrist"] == 872771344
    update = jax.jit(
        functools.partial(optimizer.train_step, cfg),
        in_shardings=(rep, layout, data),
        out_shardings=(layout, rep),
        donate_argnums=(1,),
    )
    order = r1.schedule(ds, cfg.seed, stop * BATCH).reshape(-1, BATCH)
    sampled = ds.index[order, 2]
    assert np.array_equal(
        np.bincount(sampled.ravel()), np.array(mixed.PERCENT) * (order.size // 100)
    )
    blank = {
        i: r1.tokenize(tok, p, np.array([], np.float32)) for i, p in ds.prompts.items()
    }
    settings = dict(
        batch=BATCH,
        seed=42,
        block=wrist.BLOCK,
        rtc_drop=wrist.RTC_DROP,
        state_drop=wrist.STATE_DROP,
        trainable=counts,
        windows=len(ds.index),
        prompts=dict(zip(mixed.TASKS, mixed.PROMPTS, strict=True)),
        percent=mixed.QUOTA,
        windows_per_task=dict(zip(mixed.TASKS, ds.counts, strict=True)),
        steps=stop,
        base=os.environ["R1_BASE"],
    )
    identity = folder / "settings.json"
    if identity.exists():
        assert json.loads(identity.read_text()) == settings
    r1.write(identity, settings)
    with ThreadPoolExecutor(10) as pool, ThreadPoolExecutor(1) as prefetch:

        def prepare(step):
            idx = order[step]
            obs, y = r1.batch(ds, "A", idx, stats, tok, pool)
            drop = (
                np.random.default_rng([cfg.seed, step, 17]).random(BATCH)
                < wrist.STATE_DROP
            )
            for i in np.flatnonzero(drop):
                obs.tokenized_prompt[i], obs.tokenized_prompt_mask[i] = blank[
                    ds.index[idx[i], 2]
                ]
                obs.state[i] = 0
            return (obs, y), float(drop.mean())

        if start < target:
            pending = prefetch.submit(prepare, start)
        print("data ready", settings)
        metrics = []
        clock = time.monotonic()
        for step in range(start, target):
            inputs, dropped = pending.result()
            done = step + 1
            if done < target:
                pending = prefetch.submit(prepare, done)
            if step == start:
                print("compiling", time.ctime())
            placed = jax.device_put(inputs, data)
            for attempt in range(4):
                key = (
                    train_key if not attempt else jax.random.fold_in(train_key, attempt)
                )
                with sharding.set_mesh(mesh):
                    current, info = update(key, current, placed)
                if bool(info["accepted"]):
                    if attempt:
                        print("recovered on same batch", done, attempt, time.ctime())
                    break
                assert int(current.step) == step
                detail = {k: str(float(v)) for k, v in info.items()}
                event = dict(
                    step=done,
                    attempt=attempt,
                    time=time.ctime(),
                    metrics=detail,
                    windows=ds.index[order[step]].tolist(),
                )
                print("rejected", event, flush=True)
                with (folder / "rejected.jsonl").open("a") as f:
                    print(json.dumps(event), file=f)
            else:
                if step > last_saved:
                    checkpoints.save_state(manager, current, loader, step)
                    manager.wait_until_finished()
                    print("saved", step, time.ctime())
                raise FloatingPointError(
                    f"Repeated invalid update at {done}, last valid step {step}"
                )
            if step == start:
                print(
                    "first accepted",
                    int(current.step),
                    float(info["loss"]),
                    time.ctime(),
                )
            metrics.append(dict(info, state_drop=dropped))
            if done in (1, 2, 5, 10) or done % 20 == 0:
                summary = {
                    k: float(np.mean([float(m[k]) for m in metrics], dtype=np.float64))
                    for k in metrics[0]
                }
                check(
                    np.isfinite(list(summary.values())).all()
                    and summary["grad_norm"] > 0,
                    "invalid update",
                )
                elapsed = time.monotonic() - clock
                summary.update(
                    draws=dict(
                        zip(
                            mixed.TASKS,
                            np.bincount(sampled[:done].ravel(), minlength=10).tolist(),
                            strict=True,
                        )
                    ),
                    step=done,
                    seconds_per_step=elapsed / len(metrics),
                    time=time.ctime(),
                )
                print(json.dumps(summary))
                with (folder / "metrics.jsonl").open("a") as f:
                    print(json.dumps(summary), file=f)
                r1.write(folder / "status.json", summary)
                clock = time.monotonic()
                metrics.clear()
            if done in SAVES:
                checkpoints.save_state(manager, current, loader, done)
                manager.wait_until_finished()
                check(manager.latest_step() == done, "checkpoint incomplete")
                last_saved = done
                print("saved", done, time.ctime())
                clock = time.monotonic()
finally:
    manager.close()
