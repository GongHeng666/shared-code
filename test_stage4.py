import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from openpi.models import lora

import r1
import stage4


class Adapters(nn.Module):
    @nn.compact
    def __call__(self, x):
        cfg = lora.LoRAConfig(rank=4, alpha=4)
        return tuple(
            (
                lora.Einsum((8, 8), lora_config=cfg, name="q_einsum" + suffix)(
                    "BD,DF->BF", x
                ),
                lora.FeedForward(8, 16, lora_config=cfg, name="mlp" + suffix)(x),
            )
            for suffix in ("", "_1")
        )


@unittest.skipUnless(
    hasattr(lora, "_adapter_input"), "use ./stage4.sh test with the Stage4 overlay"
)
class Stage4Tests(unittest.TestCase):
    def test_schedule_and_parameters(self):
        cfg = stage4.configure(r1.config("A", 42, Path("."), Path("."), 6000))
        self.assertEqual(cfg.lr_schedule.warmup_steps, 500)
        self.assertEqual(cfg.model.action_expert_variant, "gemma_300m_lora")

        def forward(key):
            model = cfg.model.create(key)
            return model.compute_loss(
                key, cfg.model.fake_obs(), cfg.model.fake_act(), train=True
            )

        self.assertEqual(jax.eval_shape(forward, jax.random.key(42)).shape, (1, 50))

    @unittest.skipUnless(
        hasattr(lora, "_adapter_input"), "run ./stage4.sh test for patched OpenPI"
    )
    def test_adapter_rng(self):
        model = Adapters()
        x = jnp.ones((512, 8))
        variables = model.init(jax.random.key(4), x)
        reference = model.apply(variables, x)

        def train(seed):
            return model.apply(variables, x, rngs={"dropout": jax.random.key(seed)})

        a, b = train(1), train(2)
        np.testing.assert_array_equal(reference, model.apply(variables, x))
        np.testing.assert_array_equal(a, train(1))
        np.testing.assert_array_equal(reference[0], a[0])
        for i in range(2):
            self.assertFalse(np.array_equal(a[1][i], b[1][i]))
        for name, params in variables["params"].items():
            if name.endswith("_1"):
                for k in params:
                    if "lora" in k:
                        params[k] = jnp.zeros_like(params[k])
        np.testing.assert_array_equal(model.apply(variables, x), train(2))
