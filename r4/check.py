from pathlib import Path
import jax
import jax.numpy as jnp
from flax import nnx
import wrist
import r1

cfg = r1.config("A", 42, "unused", Path("."), 20000).model


def check(key):
    m = cfg.create(key)
    m.wrist = wrist.Wrist(m.action_in_proj.out_features, nnx.Rngs(42))
    obs = cfg.fake_obs()
    actions = cfg.fake_act()
    loss = wrist.objective(m, key, obs, actions)

    def predict(**kwargs):
        return wrist.Forward(m).sample_actions(key, obs, noise=actions, **kwargs)

    return (
        loss,
        predict(),
        predict(trained_rtc_mode=True, prev_chunk_left_over=actions, inference_delay=3),
    )


print(jax.eval_shape(check, jax.random.key(1)))
w = wrist.Wrist(1024, nnx.Rngs(42))
g = jax.random.normal(jax.random.key(42), (2, 2, 256, 1152))
x = jnp.ones((2, 50, 1024))


def apply(g, mask):
    return w.attend(x, jnp.ones((2, 50)), w.memory(g, mask))


mask = jnp.ones((2, 2), bool)
r = apply(g, mask)
assert jnp.array_equal(x, x + w.gate.value * r)
assert jnp.all(apply(g, ~mask) == 0)
grad = jax.grad(lambda a: apply(a, mask).sum())(g)
assert jnp.all(jnp.linalg.norm(grad.reshape(2, 2, -1), axis=-1) > 0)
assert jnp.allclose(
    apply(g, mask.at[:, 0].set(False)),
    apply(g.at[:, 0].set(0), mask.at[:, 0].set(False)),
)
print("PASS: zero gate, camera masking, dual wrist gradients, RTC and non-RTC shape")
