"""TRON2 R5: 94-recording Stage4 experiment."""

import argparse
import fcntl
import functools
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import base_assets
import jax
import numpy as np
import runtime
import stage4
from r5_data import HERE, R5Dataset, check, digest, validate_pair


def val_loss(state, inputs):
    model = runtime.nnx.merge(state.model_def, state.params)
    model.eval()
    return model.compute_loss(jax.random.key(17), *inputs, train=False).mean()


def run(cfg, train, val, stats, tok, folder):
    batch = cfg.batch_size
    check(
        jax.default_backend() == "gpu"
        and jax.process_count() == 1
        and batch % jax.device_count() == 0,
        "single host; GPU count must divide batch",
    )
    key, init = jax.random.split(jax.random.key(cfg.seed))
    mesh = runtime.sharding.make_mesh(cfg.fsdp_devices)
    data = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(runtime.sharding.DATA_AXIS)
    )
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    loader = SimpleNamespace(
        data_config=lambda: SimpleNamespace(norm_stats=stats, asset_id=cfg.name)
    )
    manager, resume = runtime.checkpoints.initialize_checkpoint_dir(
        cfg.checkpoint_dir, keep_period=cfg.keep_period, overwrite=False, resume=True
    )
    try:
        start, stop = manager.latest_step() or 0, cfg.num_train_steps
        check(
            start < stop and (start or stop == 100),
            f"latest={start}; start at --to 100 or increase target",
        )
        state, layout = runtime.train.init_train_state(cfg, init, mesh, resume=resume)
        if resume:
            state = runtime.checkpoints.restore_state(manager, state, loader)
        check(int(state.step) == start, "optimizer step mismatch")
        update = jax.jit(
            functools.partial(runtime.train.train_step, cfg),
            in_shardings=(rep, layout, data),
            out_shardings=(layout, rep),
            donate_argnums=(1,),
        )
        evaluate = jax.jit(val_loss, in_shardings=(layout, data), out_shardings=rep)
        order = train.order(cfg.seed, stop * batch).reshape(stop, batch)
        with (
            ThreadPoolExecutor(cfg.num_workers) as pool,
            runtime.sharding.set_mesh(mesh),
        ):
            probe = np.linspace(0, len(val.index) - 1, batch, dtype=int)
            held_out = jax.device_put(runtime.batch(val, probe, stats, tok, pool), data)
            for step in range(start, stop):
                inputs = runtime.batch(train, order[step], stats, tok, pool)
                state, info = update(key, state, jax.device_put(inputs, data))
                metrics = {k: float(v) for k, v in info.items()}
                done = step + 1
                check(
                    np.isfinite(list(metrics.values())).all(),
                    f"non-finite metrics at {done}",
                )
                save = done == stop or done % cfg.save_interval == 0
                if save:
                    metrics["val_probe_loss"] = float(evaluate(state, held_out))
                    check(
                        np.isfinite(metrics["val_probe_loss"]),
                        "non-finite validation loss",
                    )
                if done == 1 or done % cfg.log_interval == 0 or save:
                    line = json.dumps(dict(step=done, **metrics))
                    print(line)
                    with (folder / "metrics.jsonl").open("a") as f:
                        print(line, file=f)
                if save:
                    runtime.checkpoints.save_state(manager, state, loader, done)
                    manager.wait_until_finished()
                    check(manager.latest_step() == done, "checkpoint incomplete")
    finally:
        manager.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "train"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=[8, 16, 32, 64], default=64)
    parser.add_argument(
        "--to",
        type=int,
        choices=[100, 500, 1000, 2000, 4000, 6000, 8000, 10000, 20000],
        default=100,
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = stage4.unpack(args.data, tmp)
        selected = stage4.selection(args.data, root)
        train, val = [R5Dataset(root, split, selected) for split in ("train", "val")]
        execute(args, train, val)


def execute(args, train, val):
    validate_pair(train, val)
    base, token = base_assets.paths()
    base_assets.verify(token, base_assets.LOCK["tokenizer"])
    tok = runtime.PaligemmaTokenizer(257)
    stats = runtime.fit(train)
    with ThreadPoolExecutor(8) as pool:
        for ds in (train, val):
            indices = np.array([a for group in ds.pools.values() for a, _ in group])
            for chunk in np.array_split(
                indices, (len(indices) + args.batch - 1) // args.batch
            ):
                obs, actions = runtime.batch(ds, chunk, stats, tok, pool)
                check(
                    actions.shape == (len(chunk), 50, 32)
                    and obs.state.shape == (len(chunk), 32)
                    and np.isfinite(actions).all()
                    and np.isfinite(obs.state).all(),
                    "batch mismatch",
                )
            print(ds.split, len(ds.records), "episodes; H50 starts", dict(ds.counts))
    prompts = {train.tasks[k]: train.prompts[k] for k in sorted(train.pools)}
    output = Path(os.environ.get("R5_RUNS", "runs")).resolve()
    cfg = stage4.configure(base, output, args.to, args.batch)
    check(
        train.counts == dict(FULL=24404, S1=5294, S2=14047, S3=10868)
        and val.counts == dict(FULL=2358, S1=755, S2=1536, S3=1746),
        "R5 window counts",
    )
    if args.command == "check":
        return
    folder = output / cfg.name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(
            mode="stage4",
            train=train.files,
            val=val.files,
            batch=args.batch,
            model=asdict(cfg.model),
            base=base_assets.prepare(),
            prompts=prompts,
            code={
                p: digest(HERE / p)
                for p in (
                    "runtime.py",
                    "stage4.py",
                    "stage4.patch",
                    "r5_data.py",
                    "train_r5.py",
                    "prompts_r5.csv",
                    "base_assets.py",
                    "base.lock",
                )
            },
        )
        path = folder / "identity.json"
        if path.exists():
            check(
                json.loads(path.read_text()) == json.loads(json.dumps(identity)),
                "run identity changed",
            )
        else:
            check(not cfg.checkpoint_dir.exists(), "checkpoint without identity")
            runtime.write(path, identity)
        runtime.write(folder / "stage_prompts.json", prompts)
        run(cfg, train, val, stats, tok, folder)


if __name__ == "__main__":
    main()
