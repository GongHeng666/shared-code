"""Check finite update selection and trace the real optimizer with abstract shapes."""

from pathlib import Path
import jax
import jax.numpy as jnp
from flax import nnx
import r1
from openpi.training import optimizer as optim
from openpi.training.utils import TrainState
import optimizer


def check_step(key):
    cfg = r1.config("A", 42, "unused", Path("."), 20000)
    model = cfg.model.create(key)
    model.wrist = optimizer.Wrist(model.action_in_proj.out_features, nnx.Rngs(key))
    state = nnx.state(model)
    tx = optim.create_optimizer(cfg.optimizer, cfg.lr_schedule, weight_decay_mask=None)
    train = TrainState(
        step=jnp.array(100),
        params=state,
        model_def=nnx.graphdef(model),
        tx=tx,
        opt_state=tx.init(state.filter(cfg.trainable_filter)),
        ema_decay=None,
        ema_params=None,
    )
    return optimizer.train_step(
        cfg, key, train, (cfg.model.fake_obs(), cfg.model.fake_act())
    )[1]


@jax.jit
def guarded(loss, norm, update):
    info = dict(loss=loss, grad_norm=norm, update_norm=update)
    ok = optimizer.valid_update(info)
    old = (jnp.array(100), jnp.array([1.0]), jnp.array([0.01]))
    candidate = (jnp.array(101), jnp.array([loss]), jnp.array([norm]))
    return optimizer.select_tree(ok, candidate, old)


for x in [
    (jnp.nan, 1.0, 2.0),
    (0.1, jnp.inf, 0.01),
    (0.1, 0.0, 0.2),
    (0.1, 0.5, jnp.nan),
]:
    step, p, m = guarded(*x)
    assert step == 100 and p[0] == 1 and m[0] == 0.01
assert guarded(0.1, 0.2, 0.3)[0] == 101
print("PASS: NaN/Inf/zero gradient rejected, previous weights and moments preserved")
print(jax.eval_shape(check_step, jax.random.key(42)))
