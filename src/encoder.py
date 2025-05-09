import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.models.vision_transformer import VisionTransformer

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet50
from torchvision.models.feature_extraction import (
    create_feature_extractor,
    get_graph_node_names,
)

from functools import partial

from agent.vit import load_checkpoint as load_vit_checkpoint
from agent.resnet import load_checkpoint as load_resnet_checkpoint


model_name_to_path = {
    # ResNet-based
    "mocov2-resnet50": "../../../pretrained/moco_v2_800ep_pretrain.pth.tar",
    "swav-resnet50": "../../../pretrained/swav_800ep_pretrain.pth.tar",
    "simsiam-resnet50": "../../../pretrained/checkpoint_0099.pth.tar",
    "densecl-resnet50": "../../../pretrained/densecl_r50_imagenet_200ep.pth",
    "pixpro-resnet50": "../../../pretrained/pixpro_base_r50_400ep_md5_919c6612.pth",
    "vicregl-resnet50": "../../../pretrained/resnet50_alpha0.9.pth",
    "vfs-resnet50": "../../../pretrained/r50_nc_sgd_cos_100e_r5_1xNx2_k400-d7ce3ad0.pth",
    "r3m-resnet50": "../../../pretrained/original_r3m.pt",
    "vip-resnet50_VIPfc": "../../../pretrained/vip.pt",
    # ViT-based
    "ibot-vit-b16": "../../../pretrained/ibot-vit-b16_checkpoint_teacher.pth",
    "vc1-vit-b16": "../../../pretrained/vc1_vitb.pth",
    "vjepa-vit-l16": "../../../pretrained/vitl16.pth.tar",
}


# Function to wrap a torchvision transform in an nn.Module
class TransformWrapper(nn.Module):
    def __init__(self, transform):
        super().__init__()
        self.transform = transform

    def forward(self, x):
        return self.transform(x)


# Function to convert torchvision transforms.Compose to nn.Sequential
def convert_transforms_to_sequential(transforms):
    modules = []
    for t in transforms.transforms:
        # Skip ToTensor since we already have a tensor
        if isinstance(t, T.ToTensor):
            continue
        if isinstance(t, T.CenterCrop):
            modules.append(T.Resize(t.size))
            continue
        modules.append(TransformWrapper(t))
    return nn.Sequential(*modules)


class Encoder(nn.Module):
    def __init__(
        self,
        root_dir,
        embedding_name,
        fp16=True,
        freeze=True,
        device="cuda",
        feat_extraction="global_feat",
    ):
        super().__init__()
        self.fp16 = fp16
        self.freeze = freeze
        self.device = device
        self.root_dir = root_dir
        self.embedding_name = embedding_name

        # Feature extraction params.
        model_path = embedding_name
        self.transform = nn.Identity()
        self.feat_extraction = feat_extraction

        # Load the encoder.
        if "timm" in self.embedding_name:
            # Load model from timm.
            vision_model = timm.create_model(
                self.embedding_name.split("/")[1],
                pretrained=True,
                num_classes=0,
            ).eval()

            transform = create_transform(
                **resolve_data_config(vision_model.pretrained_cfg, model=vision_model)
            )
            self.transform = convert_transforms_to_sequential(transform)

        elif "ibot" in self.embedding_name or "vc1" in self.embedding_name:
            model = VisionTransformer(
                patch_size=16,
                embed_dim=768,
                depth=12,
                num_heads=12,
                mlp_ratio=4,
                qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                img_size=224,
            )

            model_path = model_name_to_path[embedding_name]
            vision_model = load_vit_checkpoint(model_path, model).eval()

            del model

            self.transform = T.Normalize(
                mean=torch.tensor([0.485, 0.456, 0.406]),
                std=torch.tensor([0.229, 0.224, 0.225]),
            )
        elif "resnet50" in self.embedding_name:
            print(f"loading resnet50 from {model_path}")

            model = resnet50(weights=None)
            if "vip" in self.embedding_name:
                setattr(model, "fc", nn.Linear(2048, 1024))

            model_path = model_name_to_path[embedding_name]
            vision_model = load_resnet_checkpoint(model_path, model).eval()
            del model

            self.transform = T.Normalize(
                mean=torch.tensor([0.485, 0.456, 0.406]),
                std=torch.tensor([0.229, 0.224, 0.225]),
            )

        else:
            raise NotImplementedError

        self.vision_model = vision_model.to(device)
        nodes, _ = get_graph_node_names(self.vision_model)

        if freeze:
            for param in self.vision_model.parameters():
                param.requires_grad = False

        # Register hooks for feature extraction.
        if "vit" in self.embedding_name:
            block_index = len(vision_model.blocks) - 1
            return_nodes = {
                f"blocks.{block_index}.add_1": "feat",
                "blocks.11.attn.softmax": "attn_map",
            }

        elif "resnet" in self.embedding_name:
            extract_after_act = True if self.feat_extraction == "global_feat" else False
            node_name = "act" if extract_after_act else "add"
            extraction_node = None
            for node in reversed(nodes):
                if "layer" in node and node_name in node:
                    extraction_node = node
                    break

            if feat_extraction == "global_feat":
                return_nodes = (
                    {"fc": "feat"}
                    if "timm" in self.embedding_name
                    else {"flatten": "feat"}
                )
            elif feat_extraction == "per_patch":
                return_nodes = {extraction_node: "feat"}

        else:
            raise NotImplementedError

        self.encoder = create_feature_extractor(
            vision_model, return_nodes=return_nodes
        ).to(device)

        # freeze the encoder
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Calculate the representation dimension
        torch.random.manual_seed(42)
        dummy_input = torch.randn(1, 3, 224, 224).to(device)

        with torch.no_grad():
            dummy_input = self.transform(dummy_input)
            pvr_output = self.encoder(dummy_input)

            self.repr_dim = (
                pvr_output["feat"].shape[1]
                if ("resnet" in embedding_name and self.feat_extraction == "per_patch")
                else pvr_output["feat"].shape[-1]
            )

        del dummy_input
        del pvr_output

    def __repr__(self):
        return "encoder"

    def forward(self, obs):
        obs = obs.to(self.device)  # Ensure input is on the correct device
        return self.get_embedding(obs, is_training=True)

    def get_embedding(self, obs, is_training=False):
        if obs.shape[1] != 3:
            obs = obs[:, -3:, ...]
        obs = torch.as_tensor(obs, device=self.device)
        obs = self.transform(obs / 255.0)

        with torch.cuda.amp.autocast(enabled=self.fp16):
            embeddings = self.encoder(obs)
            if "vit" in self.embedding_name:
                embeddings = (
                    embeddings["feat"][:, 0, :]
                    if self.feat_extraction == "global_feat"
                    else embeddings["feat"][:, 1:, :]
                )

                if (  # DINOv2 has stride 7 (instead of 14). Remove every other patch.
                    "patch14_dinov2" in self.embedding_name
                    and "per_patch" in self.feat_extraction
                ):
                    num_samples = 16 * 16
                    token_seq_len = embeddings.shape[1]
                    indices = torch.linspace(
                        0, token_seq_len - 1, steps=num_samples
                    ).long()
                    embeddings = embeddings[:, indices, :]

            elif "resnet" in self.embedding_name:
                if self.feat_extraction == "per_patch":
                    # Reshape form (B, D, P, P) to (B, P*P, D)
                    embeddings = (
                        embeddings["feat"]
                        .permute(0, 2, 3, 1)
                        .reshape(
                            embeddings["feat"].shape[0],
                            -1,
                            embeddings["feat"].shape[1],
                        )
                    )

                elif self.feat_extraction == "global_feat":
                    embeddings = embeddings["feat"]
                else:
                    raise NotImplementedError

            else:
                raise NotImplementedError

            if not is_training:
                return embeddings.detach().float().cpu().numpy()
            return embeddings.float()
