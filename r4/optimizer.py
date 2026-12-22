"""Joint optimizer based on pinned openpi/scripts/train.py."""

import dataclasses
from typing import Any
from flax import nnx
import jax
import jax.numpy as jnp
import optax
from openpi.shared import array_typing as at, nnx_utils
from openpi.training import (
    config as _config,
    optimizer as _optimizer,
    sharding,
    utils as training_utils,
)
from scripts.train import _load_weights_and_validate
from wrist import Wrist, objective


def init_train_state(
    config: _config.TrainConfig,
    init_rng: at.KeyArrayLike,
    mesh: jax.sharding.Mesh,
    *,
    resume: bool,
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(
        config.optimizer, config.lr_schedule, weight_decay_mask=None
    )

    def init(
        rng: at.KeyArrayLike, partial_params: at.Params | None = None
    ) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        model.wrist = Wrist(model.action_in_proj.out_features, nnx.Rngs(rng))
        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(
            params,
            config.freeze_filter,
            lambda p: p.replace(p.value.astype(jnp.bfloat16)),
        )

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    backbone = train_state_shape.params.to_pure_dict()
    backbone.pop("wrist")
    partial_params = _load_weights_and_validate(config.weight_loader, backbone)
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


def train_step(config, rng, state, batch):
    model = nnx.merge(state.model_def, state.params)
    model.train()
    diff = nnx.DiffState(0, config.trainable_filter)
    fn = nnx.value_and_grad(objective, argnums=diff, has_aux=True)
    (loss, info), grads = fn(model, jax.random.fold_in(rng, state.step), *batch)
    params = state.params.filter(config.trainable_filter)
    info = dict(
        info,
        loss=loss,
        grad_norm=optax.global_norm(grads),
        wrist_grad=optax.global_norm(grads["wrist"]),
        proj_grad=optax.global_norm(grads["wrist"]["proj"]),
        img_grad=optax.global_norm(grads["PaliGemma"]["img"]),
    )
    updates, candidate_opt = state.tx.update(grads, state.opt_state, params)
    info["update_norm"] = optax.global_norm(updates)
    ok = valid_update(info)
    # Explicit selects preserve the prior parameters AND Adam counters/moments
    # even with donated buffers. Never multiply a rejected update by zero.
    candidate = optax.apply_updates(params, updates)
    nnx.update(model, select_tree(ok, candidate, params))
    return dataclasses.replace(
        state,
        step=state.step + ok.astype(jnp.int32),
        params=nnx.state(model),
        opt_state=select_tree(ok, candidate_opt, state.opt_state),
    ), dict(info, accepted=ok)


def valid_update(info):
    return (info["grad_norm"] > 0) & jnp.all(
        jnp.isfinite(jnp.stack(list(info.values())))
    )


def select_tree(ok, candidate, old):
    return jax.tree.map(lambda a, b: jnp.where(ok, a, b), candidate, old)
