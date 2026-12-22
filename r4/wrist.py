"""R4-B: single-frame wrist memory, shared by training and RTC sampling."""

import jax
import jax.numpy as jnp
from flax import nnx
from openpi.models import model as lib
from openpi.models.pi0 import Pi0, make_attn_mask

WRISTS = ("left_wrist_0_rgb", "right_wrist_0_rgb")
BLOCK = "block11"
RTC_DROP = 0.15
STATE_DROP = 0.05


class Wrist(nnx.Module):
    def __init__(self, width, rngs):
        self.proj = nnx.Linear(1152, 256, rngs=rngs)
        self.query = nnx.Linear(width, 256, rngs=rngs)
        self.kv = nnx.Linear(256, 512, rngs=rngs)
        self.out = nnx.Linear(256, width, rngs=rngs)
        self.norm = nnx.LayerNorm(1152, rngs=rngs)
        self.qnorm = nnx.LayerNorm(width, rngs=rngs)

        def emb(n):
            return nnx.Param(0.02 * jax.random.normal(rngs.params(), (n, 256)))

        self.row, self.col, self.cam, self.pos = emb(8), emb(8), emb(2), emb(50)
        self.time = nnx.Linear(1, 256, rngs=rngs)
        self.gate = nnx.Param(jnp.zeros(()))

    def memory(self, grids, mask):
        b = grids.shape[0]
        # Local 2x2 pooling only. Preserve camera identity and 8x8 spatial order.
        x = grids.reshape(b, 2, 8, 2, 8, 2, 1152).mean((3, 5))
        x = (
            self.proj(self.norm(x))
            + self.row.value[:, None, :]
            + self.col.value[None, :, :]
        )
        x = x + self.cam.value[:, None, None, :]
        k, v = jnp.split(self.kv(x.reshape(b, 128, 256)).reshape(b, 128, 4, 128), 2, -1)
        return k, v, jnp.repeat(mask, 64, axis=1)

    def attend(self, x, t, memory):
        k, v, mask = memory
        if t.ndim == 1:
            t = t[:, None]
        q = self.query(self.qnorm(x)) + self.pos.value + self.time(t[..., None])
        logits = jnp.einsum("bthd,bshd->bhts", q.reshape(*x.shape[:2], 4, 64), k) / 8.0
        w = jax.nn.softmax(jnp.where(mask[:, None, None, :], logits, -1e9), axis=-1)
        z = jnp.einsum("bhts,bshd->bthd", w, v).reshape(*x.shape[:2], 256)
        return self.out(z) * mask.any(1)[:, None, None]


class Forward:
    """One transient view per loss or sample. No cached arrays in checkpoints."""

    def __init__(self, model, mode="normal"):
        self.model = model
        self.mode = mode

    def __getattr__(self, k):
        return getattr(self.model, k)

    def embed_prefix(self, obs):
        tokens, masks, grids = [], [], {}
        for name, img in obs.images.items():
            z, aux = self.PaliGemma.img(img, train=False)
            tokens.append(z)
            masks.append(jnp.repeat(obs.image_masks[name][:, None], z.shape[1], axis=1))
            if name in WRISTS:
                grids[name] = aux["encoder"][BLOCK]["+mlp"]
        if obs.tokenized_prompt is not None:
            tokens.append(self.PaliGemma.llm(obs.tokenized_prompt, method="embed"))
            masks.append(obs.tokenized_prompt_mask)
        g = jnp.stack([grids[n] for n in WRISTS], 1)
        mask = jnp.stack([obs.image_masks[n] for n in WRISTS], 1)
        if self.mode == "shuffled":
            g, mask = jnp.roll(g, 1, 0), jnp.roll(mask, 1, 0)
        self.memory = self.wrist.memory(g, mask)
        z = jnp.concatenate(tokens, 1)
        return z, jnp.concatenate(masks, 1), jnp.zeros(z.shape[1], bool)

    def embed_suffix(self, obs, noisy_actions, timestep):
        x, m, a, c = self.model.embed_suffix(obs, noisy_actions, timestep)
        if self.mode != "disabled":
            r = self.wrist.attend(x, timestep, self.memory)
            x = x + (self.wrist.gate.value * r).astype(x.dtype)
        return x, m, a, c

    sample_actions = Pi0.sample_actions
    _sample_actions_trained_rtc = Pi0._sample_actions_trained_rtc
    _sample_actions_rtc = Pi0._sample_actions_rtc


def objective(model, rng, observation, actions, train=True, mode="normal"):
    view = Forward(model, mode)
    prep, nr, tr = jax.random.split(rng, 3)
    obs = lib.preprocess_observation(prep, observation, train=train)
    b, h, _ = actions.shape
    noise = jax.random.normal(nr, actions.shape)
    time = jax.random.beta(tr, 1.5, 1, (b,)) * 0.999 + 0.001
    delay = jax.random.randint(
        jax.random.fold_in(tr, 1), (b,), 0, model.rtc_simulated_delay
    )
    if train:
        delay = jnp.where(
            jax.random.bernoulli(jax.random.fold_in(tr, 2), RTC_DROP, (b,)), 0, delay
        )
    fixed = jnp.arange(h)[None, :] < delay[:, None]
    t = jnp.where(fixed, 0.0, time[:, None])
    xt = t[..., None] * noise + (1 - t[..., None]) * actions
    p, pm, pa = view.embed_prefix(obs)
    x, sm, sa, c = model.embed_suffix(obs, xt, t)
    residual = model.wrist.attend(x, t, view.memory)
    delta = model.wrist.gate.value * residual
    suffix = x if mode == "disabled" else x + delta.astype(x.dtype)
    mask = jnp.concatenate([pm, sm], 1)
    attn = make_attn_mask(mask, jnp.concatenate([pa, sa]))
    (_, y), _ = model.PaliGemma.llm(
        [p, suffix], mask=attn, positions=jnp.cumsum(mask, 1) - 1, adarms_cond=[None, c]
    )
    err = jnp.square(model.action_out_proj(y[:, -h:]) - (noise - actions)).mean(-1)
    loss = ((err * ~fixed).sum(1) / (~fixed).sum(1)).mean()
    return loss, dict(
        gate=model.wrist.gate.value,
        ratio=jnp.sqrt(jnp.mean(delta**2) / (jnp.mean(x**2) + 1e-8)),
        no_prefix=(delay == 0).mean(),
    )
