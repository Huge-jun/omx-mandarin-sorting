"""Run left small-tangerine picking with the adapted right-arm ACT policy."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.policy.act_policy import load_act_policy
from experiments.preview_left_act import fit_adapters, predict_left_actions, transfer_policy_path, valid_joints
from run_left_pick import main


def transferred_predictor(masks, device):
    matrix, offsets, _ = fit_adapters()
    path = transfer_policy_path("small")
    model = load_act_policy(path, device.type)

    def predict(top, wrist, state, pixel):
        right, left, _ = predict_left_actions(
            top, wrist, state, pixel, matrix, offsets, masks, model, device,
        )
        valid = [valid_joints(raw) and valid_joints(mapped) for raw, mapped in zip(right, left)]
        return left, valid

    return predict, model[0].config.n_action_steps, path


if __name__ == "__main__":
    main(transferred_predictor, description=__doc__, log_prefix="left_pick_transferred")
