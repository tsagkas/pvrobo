import sys

sys.path.append("../envs")

import random
import pickle
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import torch

import metaworld
import metaworld.policies as policies
from expert_demos.video import VideoRecorder


"""
Expert demos generation script adapted from:
https://github.com/siddhanthaldar/ROT
==> https://github.com/siddhanthaldar/ROT/issues/1#issuecomment-1228741807
"""

# ==== Configuration ====
ENV_NAMES = [
    "bin-picking-v2",
    # "drawer-open-v2",
    # "disassemble-v2",
    # "assembly-v2",
    # "button-press-wall-v2",
    # "pick-place-wall-v2",
    # "box-close-v2",
    # "coffee-pull-v2",
    # "shelf-place-v2",
    # "peg-insert-side-v2",
]
NUM_DEMOS = 25
SEED = 42

# ==== Policies & Cameras ====
POLICY = {
    "coffee-pull-v2": policies.SawyerCoffeePullV2Policy,
    "assembly-v2": policies.SawyerAssemblyV2Policy,
    "button-press-wall-v2": policies.SawyerButtonPressWallV2Policy,
    "box-close-v2": policies.SawyerBoxCloseV2Policy,
    "disassemble-v2": policies.SawyerDisassembleV2Policy,
    "drawer-open-v2": policies.SawyerDrawerOpenV2Policy,
    "pick-place-wall-v2": policies.SawyerPickPlaceWallV2Policy,
    "peg-insert-side-v2": policies.SawyerPegInsertionSideV2Policy,
    "shelf-place-v2": policies.SawyerShelfPlaceV2Policy,
    "bin-picking-v2": policies.SawyerBinPickingV2Policy,
}

CAMERA = {
    "coffee-pull-v2": "corner",
    "peg-insert-side-v2": "corner3",
    "bin-picking-v2": "corner",
    "box-close-v2": "corner3",
    "disassemble-v2": "corner3",
    "shelf-place-v2": "corner3",
    "button-press-wall-v2": "corner",
    "drawer-open-v2": "corner",
    "assembly-v2": "corner",
    "pick-place-wall-v2": "corner",
}

NUM_STEPS = {env: 175 for env in ENV_NAMES}

# ==== Set Seeds ====
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ==== Demo Generation ====
for env_name in ENV_NAMES:
    print(f"\n=== Generating demos for: {env_name} ===")

    # Setup
    policy = POLICY[env_name]()
    ml1 = (
        metaworld.MT1(env_name)
        if env_name
        in {
            "assembly-v2",
            "pick-place-wall-v2",
            "peg-insert-side-v2",
            "box-close-v2",
            "coffee-pull-v2",
            "stick-pull-v2",
            "sweep-v2",
            "sweep-into-v2",
            "pick-place-v2",
            "pick-out-of-hole-v2",
            "hand-insert-v2",
        }
        else metaworld.ML1(env_name)
    )
    env = ml1.train_classes[env_name]()

    save_dir = Path("expert_demos/metaworld") / env_name
    save_dir.mkdir(parents=True, exist_ok=True)
    video_recorder = VideoRecorder(save_dir, camera_name=CAMERA[env_name])

    # Output lists
    images_list, observations_list, actions_list, rewards_list = [], [], [], []
    successes, failures, episode = 0, 0, 0

    while successes < NUM_DEMOS:
        print(f"\nEpisode {episode}")
        env = ml1.train_classes[env_name]()
        task = ml1.train_tasks[episode % len(ml1.train_tasks)]
        env.set_task(task)
        observation = env.reset()
        video_recorder.init(env)
        video_recorder.record(env)

        # Episode data
        images, observations, actions, rewards = [], [], [], []
        image_stack = deque([], maxlen=3)
        goal_achieved = 0
        num_steps = NUM_STEPS[env_name]

        for _ in range(num_steps):
            # Record observation and image
            observations.append(observation)
            frame = env.render(offscreen=True, camera_name=CAMERA[env_name])
            frame = cv2.resize(frame, (224, 224))
            frame = np.transpose(frame, (2, 0, 1))
            image_stack.append(frame)
            while len(image_stack) < 3:
                image_stack.append(frame)
            images.append(np.concatenate(image_stack, axis=0))

            # Step with policy
            action = np.clip(policy.get_action(observation), -1.0, 1.0)
            actions.append(action)
            observation, reward, done, info = env.step(action)
            rewards.append(reward)
            video_recorder.record(env)
            goal_achieved += info.get("success", 0)

        # Save episode if successful
        if goal_achieved:
            print("✓ Success")
            images_list.append(np.array(images))
            observations_list.append(np.array(observations))
            actions_list.append(np.array(actions))
            rewards_list.append(np.array(rewards))
            video_recorder.save(f"demo_{episode}.mp4")
            successes += 1
        else:
            print("✗ Failure — Retrying...")
            failures += 1

        episode += 1

    # Save all demos
    payload = [images_list, observations_list, actions_list, rewards_list]
    file_path = save_dir / "expert_demos.pkl"
    with open(file_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"✓ Saved expert demos to: {file_path}")
