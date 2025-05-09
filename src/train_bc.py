#!/usr/bin/env python3
import gc
import os
import random
import warnings
from pathlib import Path

os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"

import hydra
import torch
import numpy as np

import utils
from logger import Logger
from video import VideoRecorder
from replay_buffer import make_expert_obsaction_replay_loader

from tqdm import tqdm

warnings.filterwarnings("ignore", category=DeprecationWarning)
torch.backends.cudnn.benchmark = True

from tenc import get_tenc_vectors
from demos import get_demo_data


def make_agent(obs_spec, action_spec, cfg):
    cfg.obs_shape = obs_spec[cfg.obs_type].shape
    cfg.action_shape = action_spec.shape
    return hydra.utils.instantiate(cfg)


class Workspace:
    def __init__(self, cfg, eval_only=False):
        self.work_dir = Path.cwd()
        self.cfg = cfg
        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)
        self.setup()

        (  # Load expert demonstration data.
            self.expert_demo,
            self.proprio,
            expert_action,
            self.expert_reward,
            self.proprio_means,
            self.proprio_stds,
        ) = get_demo_data(
            cfg.expert_dataset, cfg.suite.name, cfg.num_demos, cfg.obs_type
        )

        # Temporal encoding.
        self.timesteps = get_tenc_vectors(
            cfg.num_demos,
            self.proprio.shape[1],
            cfg.agent.tenc_dim,
            cfg.agent.tenc_scale,
        )

        # Store representations.
        if self.cfg.store_repr:
            assert self.cfg.obs_type == "pixels"
            expert_repr = []
            for demo in self.expert_demo:
                repr = self.agent.get_repr(demo)
                expert_repr.append(repr)
            self.expert_demo = expert_repr

        # Create expert replay loader.
        self.expert_replay_loader = make_expert_obsaction_replay_loader(
            self.expert_demo,
            expert_action,
            self.proprio,
            self.timesteps,
            self.cfg.batch_size // 2,
            self.cfg.num_demos,
            self.cfg.expert_replay_buffer_num_workers,
        )
        self.expert_replay_iter = iter(self.expert_replay_loader)

        self.timer = utils.Timer()
        self._global_step = 0
        self.store_repr = self.cfg.store_repr

        self.timesteps = torch.Tensor(self.timesteps).to(self.device)

    def setup(self):
        group_name = (
            self.cfg.exp_prefix
            + "_"
            + self.cfg.suite.name
            + "_"
            + self.cfg.task_name
            + "_"
            + self.cfg.exp_suffix
            # + exp_suffix
        )
        self.logger = Logger(
            self.work_dir,
            # "BehavioralCloning",
            use_tb=self.cfg.use_tb,
            use_wandb=self.cfg.use_wandb,
            group_name=group_name,
        )

        self.train_env = hydra.utils.call(self.cfg.suite.task_make_fn)
        self.eval_env = hydra.utils.call(self.cfg.suite.task_make_fn)

        self.agent = make_agent(
            self.train_env.observation_spec(),
            self.train_env.action_spec(),
            self.cfg.agent,
        )

        self.video_recorder = VideoRecorder(
            self.work_dir if self.cfg.save_video else None
        )

        self.cfg.suite.num_train_frames = self.cfg.num_train_frames_bc

    @property
    def global_step(self):
        return self._global_step

    @property
    def global_frame(self):
        return self.global_step * self.cfg.suite.action_repeat

    def eval(self, last_eval=False):
        step, episode, total_reward = 0, 0, 0
        eval_until_episode = utils.Until(self.cfg.suite.num_eval_episodes)

        np.random.seed(self.cfg.seed)
        random.seed(self.cfg.seed)
        if self.cfg.suite.name == "metaworld":
            self.eval_env.seed(self.cfg.seed)

        paths = []
        n_iterations = self.cfg.suite.num_eval_episodes
        progress_bar = tqdm(total=n_iterations, desc="Evaluating", leave=False)

        while eval_until_episode(episode):
            if self.cfg.agent.snapshot_path and self.cfg.task_name == "metaworld":
                from suite.metaworld import make

                self.eval_env = make(
                    name=self.cfg.task_name,
                    frame_stack=self.cfg.suite.frame_stack,
                    action_repeat=self.cfg.suite.action_repeat,
                    seed=self.cfg.seed,
                    path_to_xml=None,
                )

            progress_bar.update(1)
            path = []
            time_step = self.eval_env.reset()

            tt = 0
            if self.store_repr:
                representation = self.agent.get_repr(
                    time_step.observation[self.cfg.obs_type]
                )

                if self.cfg.suite.name == "metaworld":
                    proprio = np.array(time_step.observation["features"][0:4])
                else:
                    raise NotImplementedError(
                        f"Unknown suite name: {self.cfg.suite.name}. Supported: metaworld"
                    )
                

                # Normalize proprio.
                proprio = (proprio - np.array(self.proprio_means)) / np.array(
                    self.proprio_stds
                )
                proprio = torch.Tensor(proprio).unsqueeze(0).to(self.device)

                curr_obs = time_step.observation
                curr_obs["pixels"] = representation
                curr_obs["features"] = proprio
                time_step._replace(observation=curr_obs)

            self.video_recorder.init(self.eval_env, enabled=True)

            while not time_step.last():
                with torch.no_grad(), utils.eval_mode(self.agent):
                    timestep_mul = (
                        self.cfg.suite.action_repeat
                        if self.cfg.suite.name == "metaworld"
                        else 1
                    )

                    action = self.agent.act(
                        time_step.observation[self.cfg.obs_type],
                        self.global_step,
                        eval_mode=True,
                        proprio=time_step.observation["features"],
                        timesteps=self.timesteps[0][tt * timestep_mul],
                    )
                    tt += 1
                time_step = self.eval_env.step(action)
                if self.store_repr:
                    representation = self.agent.get_repr(
                        time_step.observation[self.cfg.obs_type]
                    )
                    proprio = time_step.observation["features"]
                    if self.cfg.suite.name == "metaworld":
                        proprio = np.array(proprio[0:4])
                    else:
                        raise NotImplementedError(
                            f"Unknown suite name: {self.cfg.suite.name}. Supported: metaworld"
                        )
                    # Normalize proprio.
                    proprio = (proprio - np.array(self.proprio_means)) / np.array(
                        self.proprio_stds
                    )
                    proprio = torch.Tensor(proprio).unsqueeze(0).to(self.device)
                    curr_obs = time_step.observation
                    curr_obs["pixels"] = representation
                    curr_obs["features"] = proprio
                    time_step._replace(observation=curr_obs)

                path.append(time_step.observation["goal_achieved"])
                self.video_recorder.record(self.eval_env)
                total_reward += time_step.reward
                step += 1

            episode += 1
            if self.cfg.suite.name == "metaworld":
                paths.append(1 if np.sum(path) > 10 else 0)
            else:
                raise NotImplementedError(
                    f"Unknown suite name: {self.cfg.suite.name}. Supported: metaworld"
                )

            self.video_recorder.save(f"{self.global_frame}_{episode}_{paths[-1]}.mp4")

        progress_bar.close()
        print(f"Success percentage: {np.mean(paths)}")
        with self.logger.log_and_dump_ctx(self.global_frame, ty="eval") as log:
            log("episode_reward", total_reward / episode)
            log("episode_length", step * self.cfg.suite.action_repeat / episode)
            log("step", self.global_step)
            log("success_percentage", np.mean(paths))

        episode_reward = total_reward / episode
        success_percentage = np.mean(paths)
        return episode_reward, success_percentage

    def train_bc(self):
        self.cfg.suite.action_repeat = 2 if self.cfg.suite.name == "metaworld" else 1

        train_until_step = utils.Until(
            self.cfg.suite.num_train_frames, self.cfg.suite.action_repeat
        )
        eval_every_step = utils.Every(
            self.cfg.suite.eval_every_frames, self.cfg.suite.action_repeat
        )
        log_every_step = utils.Every(2000, self.cfg.suite.action_repeat)

        success_percentage = 0.0
        episode_step = 0
        metrics = None

        n_iterations = self.cfg.suite.num_train_frames
        progress_bar = tqdm(
            total=n_iterations // self.cfg.suite.action_repeat,
            desc="Training",
            leave=True,
        )

        while train_until_step(self.global_step):
            progress_bar.update(1)
            if log_every_step(self.global_step):
                if metrics is not None:
                    elapsed_time, total_time = self.timer.reset()
                    episode_frame = episode_step * self.cfg.suite.action_repeat
                    with self.logger.log_and_dump_ctx(
                        self.global_frame, ty="train"
                    ) as log:
                        log("fps", episode_frame / elapsed_time)
                        log("total_time", total_time)
                        log("step", self.global_step)
                episode_step = 0

            # Evaluate if step is a multiple of eval_every_frames.
            if eval_every_step(self.global_step):
                self.logger.log(
                    "eval_total_time", self.timer.total_time(), self.global_frame
                )
                if self.global_step == 0:
                    episode_reward, success_percentage = 0.0, 0.0
                    with self.logger.log_and_dump_ctx(
                        self.global_frame, ty="eval"
                    ) as log:
                        log("episode_reward", 0)
                        log("episode_length", 0)
                        log("step", self.global_step)
                        log("success_percentage", 0)
                else:
                    episode_reward, _ = self.eval()

            # Update 1 step
            metrics = self.agent.update(self.expert_replay_iter, self.global_step)
            if self.global_step % self.cfg.log_freq == 0:
                self.logger.log_metrics(metrics, self.global_frame, ty="train")

            self._global_step += 1
            episode_step += 1
        progress_bar.close()

        # Final evaluation.
        self.logger.log("eval_total_time", self.timer.total_time(), self.global_frame)
        self.cfg.suite.num_eval_episodes = 100
        episode_reward, success_percentage = self.eval(last_eval=True)
        self.save_snapshot(name="last")
        return episode_reward, success_percentage

    def save_snapshot(self, name="best"):
        snapshot = self.work_dir / f"snapshot_{name}.pt"
        keys_to_save = ["timer", "_global_step"]
        payload = {k: self.__dict__[k] for k in keys_to_save}
        payload.update(self.agent.save_snapshot())
        with snapshot.open("wb") as f:
            torch.save(payload, f)

    def load_snapshot(self, snapshot):
        with open(snapshot, "rb") as f:
            payload = torch.load(f, map_location=self.device)
        for k, v in payload.items():
            if k in ["_global_step", "timer"]:
                self.__dict__[k] = v
        self.agent.load_snapshot(payload)


@hydra.main(config_path="cfgs", config_name="config")
def main(cfg):
    root_dir = Path.cwd()
    utils.create_csv(root_dir, cfg)

    from train_bc import Workspace as W

    if cfg.agent.snapshot_path:
        workspace = W(cfg, eval_only=True)
        workspace.load_snapshot(cfg.agent.snapshot_path)
        print(f"Loaded snapshot: {cfg.agent.snapshot_path}")
        workspace.cfg.suite.num_eval_episodes = 100
        episode_reward, success_percentage = workspace.eval(last_eval=True)
        print(f"e: {episode_reward}, s: {success_percentage}")
        utils.write_to_csv(root_dir, cfg, episode_reward, success_percentage)
    else:
        workspace = W(cfg, eval_only=False)
        episode_reward, success_percentage = workspace.train_bc()
        utils.write_to_csv(root_dir, cfg, episode_reward, success_percentage)
    print("Done training")


if __name__ == "__main__":
    main()
