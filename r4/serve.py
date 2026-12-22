"""Serve a R4-B checkpoint from the TRON2 OpenPI environment."""

import argparse
import logging
from pathlib import Path
import dataclasses
from flax import nnx
import jax
from openpi.models.pi0 import Pi0
from wrist import Wrist, Forward
from mixed import TASKS, PROMPTS

import numpy as np
from openpi.models.pi0_config import Pi0Config
from openpi.policies import policy_config, tron2_policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.shared import normalize
from openpi.training.config import LeRobotTronDataConfig, TrainConfig

ASSET_ID = "R4-B-Mix-42"
HORIZON = 50
PHYSICAL_DIM = 16


class R4Policy(Pi0):
    def sample_actions(self, rng, observation, **kwargs):
        return Forward(self).sample_actions(rng, observation, **kwargs)


@dataclasses.dataclass(frozen=True)
class R4Config(Pi0Config):
    def create(self, rng):
        k1, k2 = jax.random.split(rng)
        m = R4Policy(self, rngs=nnx.Rngs(k1))
        m.wrist = Wrist(m.action_in_proj.out_features, nnx.Rngs(k2))
        return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--stage", default="FULL")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.stage not in TASKS:
        parser.error(f"stage must be one of {TASKS}")
    prompt = PROMPTS[TASKS.index(args.stage)]
    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / "params").is_dir():
        parser.error(f"missing params in {checkpoint}")
    stats = normalize.load(checkpoint / "assets" / ASSET_ID)
    tron2_policy.validate_tron2_norm_stats(
        stats, state_dim=PHYSICAL_DIM, action_dim=PHYSICAL_DIM
    )

    config = TrainConfig(
        name="pi05_tron2_seal1215_r4b",
        model=R4Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m",
            max_token_len=256,
            action_horizon=HORIZON,
            action_dim=32,
            rtc_training_simulated_delay=10,
        ),
        data=LeRobotTronDataConfig(
            repo_id=ASSET_ID,
            use_delta_joint_actions=False,
            adapt_to_pi=False,
        ),
        policy_metadata={
            "action_horizon": HORIZON,
            "state_dim": PHYSICAL_DIM,
            "action_dim": PHYSICAL_DIM,
            "rtc_enabled": True,
            "checkpoint_step": checkpoint.name,
        },
    )
    policy = policy_config.create_trained_policy(
        config, checkpoint, default_prompt=prompt, norm_stats=stats
    )
    if args.smoke_test:
        observation = {
            "state": np.asarray(stats["state"].mean, dtype=np.float32),
            "images": {
                camera: np.zeros((3, 224, 224), dtype=np.uint8)
                for camera in tron2_policy.Tron2Inputs.EXPECTED_CAMERAS
            },
        }
        actions = np.asarray(policy.infer(observation)["actions"])
        if actions.shape != (HORIZON, PHYSICAL_DIM) or not np.isfinite(actions).all():
            raise RuntimeError(f"invalid policy output: {actions.shape}")
        print(f"PASS: checkpoint {checkpoint.name}, action shape {actions.shape}")
        return
    WebsocketPolicyServer(
        policy, host=args.host, port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
