import pickle
import numpy as np


def get_demo_data(demos_path, suite_name, num_demos=25, obs_type="pixels"):
    if "hdf5" not in demos_path:
        with open(demos_path, "rb") as f:
            if obs_type == "pixels":
                (
                    expert_demo,
                    proprio,
                    expert_action,
                    expert_reward,
                ) = pickle.load(f)
            else:
                raise NotImplementedError

    expert_demo = expert_demo[:num_demos]
    expert_reward = np.mean(expert_reward[:num_demos])

    # Process proprio to isolate robot info.
    if suite_name == "metaworld":
        proprio_dim = 4
        proprio = np.array(proprio)[:num_demos, :, 0:proprio_dim]  # xyz + gripper width
    else:
        raise NotImplementedError(
            f"Unknown suite name: {suite_name}. Supported: metaworld"
        )
    # Normalise proprio.
    means, std = [], []
    for i in range(proprio_dim):
        means.append(np.mean(proprio[:, :, i]))
        std.append(np.std(proprio[:, :, i]))
    proprio_means = means
    proprio_stds = std

    # drawer-open-v2 gripper width is always 1.
    if proprio_means[-1] == 1 and proprio_stds[-1] == 0:
        proprio_means[-1], proprio_stds[-1] = 1, 1

    # Normalize proprio
    proprio = (proprio - np.array(proprio_means)) / np.array(proprio_stds)

    return (
        expert_demo,
        proprio,
        expert_action,
        expert_reward,
        proprio_means,
        proprio_stds,
    )
