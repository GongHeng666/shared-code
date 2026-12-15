import functools
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import av
import jax
import numpy as np
import optax
from openpi.training.utils import TrainState
import r1
import samples


def episode():
    n = 96
    x = np.arange(n * 16, dtype=np.float32).reshape(n, 16) / 1000
    ee = np.zeros((n, 30), np.float32)
    ee[:, :16] = x
    ee[:, [22, 29]] = 1
    return dict(
        base=x,
        ee=ee,
        effort=x + 1,
        action=x + 2,
        frame=np.arange(n) + 12,
        task=np.zeros(n, int),
        time=(np.arange(n) + 12) / 30,
    )


class Tests(unittest.TestCase):
    def test_stages(self):
        for start, stop in [
            (0, 100),
            (100, 2000),
            (2000, 30000),
            (10000, 20000),
            (20000, 30000),
            (28000, 30000),
        ]:
            r1.validate_stage(start, stop)
        for start, stop in [(0, 30000), (100, 30000), (2000, 25000), (30000, 30000)]:
            with self.assertRaises(ValueError):
                r1.validate_stage(start, stop)
        configs = [r1.config(group, 42, ".", "runs", 30000) for group in "ABC"]
        for cfg in configs:
            self.assertEqual(cfg.num_train_steps, 30000)
            self.assertEqual(cfg.lr_schedule.decay_steps, 30000)
            self.assertEqual(cfg.batch_size, 32)
            self.assertEqual(cfg.model, configs[0].model)
            self.assertEqual(cfg.optimizer, configs[0].optimizer)
            self.assertEqual(cfg.lr_schedule, configs[0].lr_schedule)
            schedule = cfg.lr_schedule.create()
            self.assertAlmostEqual(float(schedule(1000)), 2.5e-5, places=10)
            self.assertAlmostEqual(float(schedule(30000)), 2.5e-6, places=10)
        current = {"code": {"r1.py": "new"}, "seed": 42}
        self.assertFalse(r1.compatible_identity(dict(current, seed=7), current))

    def test_windows(self):
        ep = episode()
        rows = [
            dict(split="train", episode_index=0, start=4, stop_exclusive=46, task="S1")
        ]
        index = samples.expand(rows, {0: ep}, "train")
        self.assertEqual(index[:, 1].tolist(), list(range(4, 46)))
        with self.assertRaises(ValueError):
            samples.expand(rows + rows, {0: ep}, "train")
        ep["task"][94] = 1
        with self.assertRaises(ValueError):
            samples.expand(rows, {0: ep}, "train")

    def test_resume(self):
        n = 262616
        full = samples.sequence(n, 42, 0, 30000 * 32)
        self.assertEqual(len(set(full[:n])), n)
        np.testing.assert_array_equal(
            full[n : n + 5], np.random.default_rng(43).permutation(n)[:5]
        )
        for step in [100, 2000, 8206, 10000, 20000, 29999]:
            offset = step * 32
            np.testing.assert_array_equal(
                samples.sequence(n, 42, offset, 32), full[offset : offset + 32]
            )

    def test_batch(self):
        ds = object.__new__(samples.Dataset)
        ep = episode()
        ds.episodes = {0: ep}
        ds.split = "train"
        ds.index = np.array([(0, i, 0) for i in range(4, 46)])
        ds.prompts = dict(enumerate(samples.PROMPTS))
        ds.images = lambda i: {
            k: np.zeros((224, 224, 3), np.uint8) for k in samples.CAMERAS
        }
        tok = r1.PaligemmaTokenizer(257)
        for group in "ABC":
            stats = r1.fit(ds, group)
            report = r1.audit(ds, group, 42, stats, tok)
            for j, (_, t, _) in enumerate(report["rows"]):
                np.testing.assert_array_equal(
                    report["actions"][j], ep["action"][t : t + 50]
                )
                np.testing.assert_array_equal(report["state"][j][:16], ep["base"][t])
                if group == "C":
                    np.testing.assert_allclose(
                        report["state"][j][16:],
                        ep["effort"][t - 4 : t + 1, :14].mean(0),
                    )
                if group == "B":
                    np.testing.assert_array_equal(report["state"][j], ep["ee"][t])
                self.assertEqual(sum(report["loss_mask"][j]), 50 - report["delay"][j])
            self.assertEqual(json.loads(json.dumps(report)), report)
        ds.split = "val"
        with self.assertRaises(ValueError):
            r1.fit(ds, "A")

    def test_video(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.mp4"
            with av.open(str(path), "w") as out:
                stream = out.add_stream("mpeg4", rate=30)
                stream.width, stream.height = 640, 480
                for i in range(20):
                    frame = av.VideoFrame.from_ndarray(
                        np.full((480, 640, 3), 10 * i, np.uint8), format="rgb24"
                    )
                    out.mux(stream.encode(frame))
                out.mux(stream.encode())
            self.assertLess(abs(samples.decode(path, 12 / 30).mean() - 120), 6)

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            manager, _ = r1.checkpoints.initialize_checkpoint_dir(
                Path(d) / "ckpt", keep_period=2000, overwrite=False, resume=True
            )
            tx = optax.adamw(1e-4)
            graph, params = r1.nnx.split(r1.nnx.Linear(2, 3, rngs=r1.nnx.Rngs(0)))
            _, opt = tx.update(params, tx.init(params), params)
            current = TrainState(
                step=jax.numpy.array(100),
                params=params,
                model_def=graph,
                ema_decay=None,
                tx=tx,
                opt_state=opt,
            )
            loader = SimpleNamespace(
                data_config=lambda: SimpleNamespace(norm_stats=None)
            )
            try:
                r1.checkpoints.save_state(manager, current, loader, 100)
                manager.wait_until_finished()
                restored = r1.checkpoints.restore_state(manager, current, loader)
                self.assertEqual(int(restored.step), 100)
                jax.tree.map(
                    np.testing.assert_array_equal, restored.opt_state, current.opt_state
                )
            finally:
                manager.close()

    def test_train_shape(self):
        cfg = r1.config("C", 42, ".", "runs", 100)
        mesh = r1.sharding.make_mesh(1)
        key = jax.random.key(42)
        current, _ = r1.train.init_train_state(cfg, key, mesh, resume=True)
        with r1.sharding.set_mesh(mesh):
            _, info = jax.eval_shape(
                functools.partial(r1.train.train_step, cfg),
                key,
                current,
                cfg.model.inputs_spec(batch_size=32),
            )
        self.assertEqual(info["loss"].shape, ())


if __name__ == "__main__":
    unittest.main()
