"""Load the validated ACT checkpoints used for picking."""

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from src.kinematics.omx_fk import WORKSPACE


DEPLOYED_CHECKPOINTS = {
    ("right", "small"): "act_right_120000_20261210_145546/act_small_roi",
    ("right", "large"): "act_right_120000_20261210_145546/act_large_roi",
    ("left", "small"): "act_left_120000_20261210_145553/act_left_small_roi",
    ("left", "large"): "act_left_120000_20261210_145553/act_left_large_roi",
}
DEPLOYED_STEPS = {"right": 120_000, "left": 80_000}


def deployed_policy_path(arm, size):
    return (WORKSPACE / "outputs" / DEPLOYED_CHECKPOINTS[arm, size] / "checkpoints"
            / f"{DEPLOYED_STEPS[arm]:06d}" / "pretrained_model")


def load_act_policy(path, device):
    path = path.resolve(strict=True)
    config = PreTrainedConfig.from_pretrained(path, cli_overrides=[f"--device={device}", "--n_action_steps=20"])
    policy = ACTPolicy.from_pretrained(path, config=config, strict=True)
    pre, post = make_pre_post_processors(
        policy_cfg=config, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
    )
    return policy, pre, post
