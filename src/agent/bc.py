import torch

import utils
from agent.bc_actor import Actor, EncoderWrapper


class BCAgent:
    def __init__(
        self,
        root_dir,
        obs_shape,
        action_shape,
        device,
        lr,
        feature_dim,
        hidden_dim,
        stddev_schedule,
        stddev_clip,
        use_tb,
        augment,
        suite_name,
        obs_type,
        backbone,
        embedding_name,
        freeze,
        fp16,
        use_encoded_repr,
        snapshot_path,
        feat_extraction,
        num_heads,
        positional_encoding,
        use_proprio,
        use_tenc,
        tenc_dim,
        supervise_proprio,
        supervision_mode,
        tenc_scale,
    ):

        self.root_dir = root_dir
        self.device = device
        self.lr = lr
        self.stddev_schedule = stddev_schedule
        self.stddev_clip = stddev_clip
        self.augment = augment
        self.fp16 = fp16
        self.encode_repr = not use_encoded_repr
        self.use_encoder = True if obs_type == "pixels" else False
        self.snapshot_path = snapshot_path
        self.feat_extraction = feat_extraction
        self.num_heads = num_heads
        self.positional_encoding = positional_encoding

        self.use_proprio = use_proprio

        self.use_tenc = use_tenc
        self.tenc_dim = tenc_dim
        self.tenc_scale = tenc_scale

        # model
        if "," in embedding_name:
            embedding_name = embedding_name.split(",")
        else:
            embedding_name = [embedding_name]
        self.encoder = EncoderWrapper(
            self.root_dir,
            embedding_name,
            device,
            feat_extraction=self.feat_extraction,
        )
        repr_dim = self.encoder.repr_dim

        self.freeze_encoder = freeze

        if suite_name == "metaworld":
            proprio_dim = 4
        else:
            raise NotImplementedError(
                f"Unknown suite name: {suite_name}. Supported: metaworld"
            )

        self.actor = Actor(
            repr_dim=repr_dim,
            action_shape=action_shape,
            feat_extraction=self.feat_extraction,
            positional_encoding=self.positional_encoding,
            num_heads=self.num_heads,
            use_proprio=self.use_proprio,
            proprio_dim=proprio_dim,
            use_tenc=self.use_tenc,
            tenc_dim=self.tenc_dim,
        ).to(device)

        # optimizers
        if self.use_encoder and not self.freeze_encoder:
            raise NotImplementedError(
                "Encoder training is not supported yet. Please set freeze_encoder=True"
            )
            self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)

        if self.feat_extraction == "per_patch":
            self.actor_opt = torch.optim.AdamW(
                self.actor.parameters(), lr=1e-4, weight_decay=0.01
            )
            num_warmpup_steps = 1500
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.actor_opt,
                start_factor=1e-7,  # Start with initial_lr
                end_factor=1,  # Transition to 0.001
                total_iters=num_warmpup_steps,  # 750 iterations
            )
            cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.actor_opt, T_max=40_000 - num_warmpup_steps, eta_min=1e-7
            )
            self.scheduler = torch.optim.lr_scheduler.SequentialLR(
                self.actor_opt,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[num_warmpup_steps],
            )

        # data augmentation
        self.aug = utils.RandomShiftsAug(pad=6)

        self.train(False)

    def __repr__(self):
        return "bc"

    def train(self, training=True):
        self.training = training
        if self.use_encoder and not self.freeze_encoder:
            self.encoder.train(training)
        self.actor.train(training)

    def get_repr(self, obs):
        obs = torch.as_tensor(obs, device=self.device)
        obs_shape = obs.shape
        if len(obs_shape) == 3:
            obs = obs.unsqueeze(0)

        with torch.cuda.amp.autocast(enabled=self.fp16):
            repr = self.encoder(obs)
        repr = repr.float().cpu().numpy()

        if len(obs_shape) == 3:
            return repr[0]
        else:
            return repr

    def act(self, obs, step, eval_mode, proprio=None, timesteps=None):
        obs = torch.as_tensor(obs, device=self.device)

        obs = (
            self.encoder(obs.unsqueeze(0))
            if self.use_encoder and self.encode_repr
            else obs.unsqueeze(0)
        )

        stddev = utils.schedule(self.stddev_schedule, step)
        dist, attn_weights, latent_repr = self.actor(obs, stddev, proprio, timesteps)

        if eval_mode:
            action = dist.mean
        else:
            action = dist.sample(clip=None)
        return action.cpu().numpy()[0]

    def update(self, expert_replay_iter, step):
        metrics = dict()

        batch = next(expert_replay_iter)
        obs, action, proprio, timesteps = utils.to_torch(batch, self.device)
        action = action.float()
        if self.use_proprio:
            proprio = proprio.float()
        else:
            proprio = None

        if self.use_tenc:
            timesteps = timesteps.float()

        if self.use_encoder and self.augment:
            obs = self.aug(obs.float())
        else:
            obs = obs.float()

        if self.use_encoder and self.encode_repr:
            with torch.cuda.amp.autocast(enabled=self.fp16):
                obs = self.encoder(obs)
            obs = obs.float()

        stddev = utils.schedule(self.stddev_schedule, step)
        dist, attn_weights, latent_repr = self.actor(obs, stddev, proprio, timesteps)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        actor_loss = -log_prob.mean()

        if self.use_encoder and not self.freeze_encoder:
            self.encoder_opt.zero_grad(set_to_none=True)
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        if self.use_encoder and not self.freeze_encoder:
            self.encoder_opt.step()
        self.actor_opt.step()
        if self.feat_extraction == "per_patch":
            self.scheduler.step()

        metrics["actor_loss"] = actor_loss.item()
        metrics["actor_logprob"] = log_prob.mean().item()
        metrics["actor_ent"] = dist.entropy().sum(dim=-1).mean().item()

        # log learning rate
        metrics["actor_lr"] = self.actor_opt.param_groups[0]["lr"]

        return metrics

    def save_snapshot(self):
        keys_to_save = ["actor"]
        payload = {k: self.__dict__[k] for k in keys_to_save}
        return payload

    def load_snapshot(self, payload):
        for k, v in payload.items():
            self.__dict__[k] = v

        # Update optimizers
        if self.use_encoder and not self.freeze_encoder:
            self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=self.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
