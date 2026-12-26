"""Train one native left-arm ACT policy using the matching right-arm ROI settings."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import os

from src.kinematics.omx_fk import POSITION_FIELDS, WORKSPACE


ACTION_FIELDS = [*POSITION_FIELDS, "gripper.pos"]
STATE_FIELDS = [*ACTION_FIELDS, "target.cx_norm", "target.cy_norm"]


def training_arguments(size, dataset):
    if not dataset.name.startswith(f"omx_left_{size}_"):
        raise ValueError(f"Expected a left-arm {size} dataset named omx_left_{size}_…")
    info = json.loads((dataset / "meta/info.json").read_text())
    if info["total_episodes"] == 0:
        raise ValueError("The dataset has no recorded episodes.")

    output = WORKSPACE / "outputs" / f"act_left_{size}_roi"
    reference = WORKSPACE / "outputs" / f"act_{size}_roi/checkpoints/last/pretrained_model/train_config.json"
    settings = json.loads(reference.read_text())
    features = info["features"]
    for name, fields in (("observation.state", STATE_FIELDS), ("action", ACTION_FIELDS)):
        if features.get(name, {}).get("names") != fields:
            raise ValueError(f"The recorded {name} fields differ from the expected ROI data.")
    for name in ("observation.images.top", "observation.images.wrist"):
        recorded_shape = features.get(name, {}).get("shape", [])
        if len(recorded_shape) != 3 or [recorded_shape[2], *recorded_shape[:2]] != settings["policy"]["input_features"][name]["shape"]:
            raise ValueError(f"{name} resolution differs from the matching right-arm ROI configuration.")

    overrides = [
        f"--dataset.repo_id=local/{dataset.name}",
        f"--dataset.root={dataset}",
        f"--output_dir={output}",
        f"--job_name={output.name}",
        "--resume=false",
        "--policy.push_to_hub=false",
    ]
    return info, reference, overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("small", "large"))
    parser.add_argument("dataset", type=Path, help="Root of a completed left-arm ROI recording")
    parser.add_argument("--check", action="store_true", help="Validate the dataset and training configuration without starting training")
    args = parser.parse_args()
    dataset = args.dataset.resolve()

    try:
        info, reference, overrides = training_arguments(args.size, dataset)
        if args.check:
            from lerobot.configs.train import TrainPipelineConfig

            config = TrainPipelineConfig.from_pretrained(reference, cli_args=overrides)
            config.validate()
            assert config.policy is not None
            print(f"Dataset {dataset} ({info['total_episodes']} episodes at {info['fps']} fps)")
            print(f"ACT training: {config.steps:,} steps, batch size {config.batch_size}, "
                  f"checkpoint every {config.save_freq:,} steps")
            print(f"Training output: {config.output_dir}")
            return
        train = WORKSPACE / ".venv/bin/lerobot-train"
        os.execv(train, [str(train), f"--config_path={reference}", *overrides])
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
