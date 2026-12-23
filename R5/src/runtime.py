import json

import numpy as np
from flax import nnx as nnx
from flax.traverse_util import flatten_dict
from openpi import transforms
from openpi.models.model import Observation
from openpi.models.tokenizer import PaligemmaTokenizer as PaligemmaTokenizer
from openpi.shared import normalize
from openpi.training import checkpoints as checkpoints
from openpi.training import sharding as sharding
from r5_data import CAMERAS, check
from scripts import train as train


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


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def fit(ds):
    check(ds.split == "train", "normalization requires train")
    stats = {k: normalize.RunningStats() for k in ("state", "actions")}
    for start in range(0, len(ds.index), 8192):
        for key, v in ds.numeric(
            np.arange(start, min(start + 8192, len(ds.index)))
        ).items():
            stats[key].update(v.astype(np.float64))
    return {k: v.get_statistics() for k, v in stats.items()}


def tokenize(tok, prompt, x):
    # One extra token makes any overflow fatal, including an exact 257-token prompt.
    ids, mask = tok.tokenize(prompt, x)
    check(len(ids) == 257 and not mask[-1], "R5 prompt exceeds 256 tokens")
    return ids[:256].astype(np.int32), mask[:256]


def batch(ds, idx, stats, tok, pool):
    def image(i):
        return transforms.ResizeImages(224, 224)({"image": ds.images(i)})["image"]

    frames = pool.map(image, idx)
    data = transforms.Normalize(stats, use_quantiles=True, strict=True)(ds.numeric(idx))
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
