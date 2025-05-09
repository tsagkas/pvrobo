import torch
from torch import nn

import utils

from encoder import Encoder
from agent.afa import AttentionPoolLatent

class EncoderWrapper(nn.Module):
    def __init__(
        self,
        root_dir,
        embedding_names,
        device,
        feat_extraction="global_feat",
    ):
        super(EncoderWrapper, self).__init__()
        self.encoders = []
        for ename in embedding_names:
            if ename not in [
                "ibot-vit-b16",
                "mocov2-resnet50",
                "simsiam-resnet50",
                "swav-resnet50",
                "densecl-resnet50",
                "pixpro-resnet50",
                "vicregl-resnet50",
                "vfs-resnet50",
                "r3m-resnet50",
                "vip-resnet50_VIPfc",
                "vc1-vit-b16",
            ]:
                ename = "timm/" + ename
            self.encoders.append(
                Encoder(
                    device=device,
                    embedding_name=ename,
                    feat_extraction=feat_extraction, 
                    root_dir=root_dir,
                ).to(device)
            )

        self.repr_dim = 0
        for encoder in self.encoders:
            self.repr_dim += encoder.repr_dim

    def __repr__(self):
        return "encoder"

    def forward(self, obs):
        embeddings = []
        for encoder in self.encoders:
            emb = encoder(obs)
            # Normalize emb to have unit norm
            emb = emb / emb.norm(dim=-1, keepdim=True)
            embeddings.append(emb)
        return torch.cat(embeddings, dim=-1)


class Actor(nn.Module):
    def __init__(
        self,
        repr_dim,
        action_shape,
        feat_extraction,
        positional_encoding,
        num_heads=8,
        use_proprio=False,
        proprio_dim=4,
        use_tenc=False,
        tenc_dim=128,
        tenc_scale=None,
    ):
        super().__init__()
        self.feat_extraction = feat_extraction
        self.use_proprio = use_proprio
        self.use_tenc = use_tenc

        if self.feat_extraction == "per_patch":
            self.probe_block = AttentionPoolLatent(
                in_features=repr_dim,
                num_heads=num_heads,
                positional_encoding=positional_encoding,
                external_query=False,  #! QUERY FROM PROPRIO (False)
            )
            print(
                f"Number of trainable parameters in probe_block: {self.probe_block.get_number_of_trainable_params()}"
            )


        self.layer_norm_obs = nn.LayerNorm(repr_dim)
        if self.use_proprio:
            repr_dim += proprio_dim

        if self.use_tenc:
            repr_dim += tenc_dim
        policy_list = [nn.LayerNorm(repr_dim)]
        policy_list.append(nn.Linear(repr_dim, 512))
        policy_list.append(nn.ReLU(inplace=True))
        policy_list.append(nn.Linear(512, 256))
        policy_list.append(nn.ReLU(inplace=True))
        policy_list.append(nn.Linear(256, 128))
        policy_list.append(nn.ReLU(inplace=True))
        policy_list.append(nn.Linear(128, action_shape[0]))
        self.policy = nn.Sequential(*policy_list)
        print(
            "Policy Net:",
            sum(p.numel() for p in self.policy.parameters() if p.requires_grad),
        )

        self.apply(utils.weight_init)

    def forward(self, obs, std, proprio=None, timestep=None):
        if self.feat_extraction == "per_patch":
            obs_latent, attn_weights = self.probe_block(obs, query=None)
            obs = obs_latent.clone()

        if self.use_proprio:
            obs = self.layer_norm_obs(obs)
            obs = torch.cat([obs, proprio], dim=-1)

        if self.use_tenc:
            if len(timestep.shape) == 1:
                timestep = timestep.unsqueeze(0)

            obs = torch.cat([obs, timestep], dim=-1)
        mu = self.policy(obs)
        mu = torch.tanh(mu)
        std = torch.ones_like(mu) * std

        dist = utils.TruncatedNormal(mu, std)
        if self.feat_extraction == "per_patch":
            return dist, attn_weights, obs_latent
        return dist, None, None


class Proprio2Query(nn.Module):
    def __init__(self, repr_dim, input_dim=None):
        assert input_dim is not None
        super().__init__()
        proprio_list = [
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, repr_dim),
        ]
        self.proprio = nn.Sequential(*proprio_list)

    def forward(self, proprio):
        return self.proprio(proprio)


class Query2Proprio(nn.Module):
    def __init__(self, repr_dim):
        super().__init__()
        proprio_list = [
            nn.LayerNorm(repr_dim),
            nn.Linear(repr_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 4),
        ]
        self.proprio = nn.Sequential(*proprio_list)

    def forward(self, obs):
        return self.proprio(obs)


class Action2Proprio(nn.Module):
    def __init__(self):
        super().__init__()
        proprio_list = [
            nn.LayerNorm(4),
            nn.Linear(4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 4),
        ]
        self.proprio = nn.Sequential(*proprio_list)

    def forward(self, action):
        return self.proprio(action)

