"""Habitat navigation policy with ResNet and pretrained vision encoders."""

from collections import OrderedDict
from typing import Dict, List, Optional

import numpy as np
import torch
from gym import spaces
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T

from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.rl.ddppo.policy import resnet
from habitat_baselines.rl.ddppo.policy.resnet_policy import (
    PointNavResNetNet,
    PointNavResNetPolicy,
    ResNetEncoder,
)
from habitat_baselines.rl.ppo import NetPolicy

from extreme_transfer.models.dino import DINO_BACKBONES, DINOCCAEncoder, DINOEncoder, DINOPredEncoder

RESNET_BACKBONES = (
    "resnet18",
    "resnet50",
    "resneXt50",
    "se_resnet50",
    "se_resneXt50",
    "se_resneXt101",
)
CLIP_BACKBONES = ("resnet50_clip_avgpool", "resnet50_clip_attnpool")


class FixedSizeResNetEncoder(ResNetEncoder):
    """Habitat's ResNet encoder with a domain-independent 256px input."""

    def __init__(self, observation_space, baseplanes, ngroups, make_backbone):
        resized_space = spaces.Dict(
            {
                key: spaces.Box(
                    low=float(space.low.min()),
                    high=float(space.high.max()),
                    shape=(256, 256, space.shape[2]),
                    dtype=space.dtype,
                )
                for key, space in observation_space.spaces.items()
            }
        )
        super().__init__(
            resized_space,
            baseplanes=baseplanes,
            ngroups=ngroups,
            make_backbone=make_backbone,
            normalize_visual_inputs=False,
        )
        self.resize = T.Resize((256, 256))

    def forward(self, observations: Dict[str, torch.Tensor]):
        if self.is_blind:
            return None
        channels = []
        for key in self.visual_keys:
            image = observations[key].permute(0, 3, 1, 2)
            if self.key_needs_rescaling[key] is not None:
                image = image.float() * self.key_needs_rescaling[key]
            channels.append(self.resize(image))
        features = F.avg_pool2d(torch.cat(channels, dim=1), 2)
        features = self.running_mean_and_var(features)
        return self.compression(self.backbone(features))


class TransferNavNet(PointNavResNetNet):
    def __init__(
        self,
        observation_space,
        action_space,
        hidden_size,
        num_recurrent_layers,
        rnn_type,
        backbone,
        resnet_baseplanes,
        normalize_visual_inputs,
        fuse_keys,
        force_blind_policy=False,
        discrete_actions=True,
        cca_model_path=None,
        high_fid=True,
        pred_model_path=None,
    ):
        upstream_backbone = (
            backbone if backbone in RESNET_BACKBONES + CLIP_BACKBONES else "resnet18"
        )
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            hidden_size=hidden_size,
            num_recurrent_layers=num_recurrent_layers,
            rnn_type=rnn_type,
            backbone=upstream_backbone,
            resnet_baseplanes=resnet_baseplanes,
            normalize_visual_inputs=normalize_visual_inputs,
            fuse_keys=fuse_keys,
            force_blind_policy=force_blind_policy,
            discrete_actions=discrete_actions,
        )
        if force_blind_policy or backbone in CLIP_BACKBONES:
            return

        if backbone in RESNET_BACKBONES:
            visual_space = spaces.Dict(
                {
                    key: observation_space.spaces[key]
                    for key in self.visual_encoder.visual_keys
                }
            )
            encoder = FixedSizeResNetEncoder(
                visual_space,
                baseplanes=resnet_baseplanes,
                ngroups=resnet_baseplanes // 2,
                make_backbone=getattr(resnet, backbone),
            )
        elif backbone == "dino_base":
            encoder = DINOEncoder(observation_space)
        elif backbone == "dino_cca":
            encoder = DINOCCAEncoder(observation_space, cca_model_path, high_fid)
        elif backbone == "dino_pred":
            encoder = DINOPredEncoder(observation_space, pred_model_path, high_fid)
        else:
            raise ValueError(f"unknown backbone {backbone!r}")

        self.visual_encoder = encoder
        if not encoder.is_blind:
            self.visual_fc = nn.Sequential(
                nn.Flatten(),
                nn.Linear(int(np.prod(encoder.output_shape)), hidden_size),
                nn.ReLU(True),
            )
            if backbone in ("dino_base", "dino_pred"):
                # Habitat caches visual_encoder; keep the trainable projection in the head.
                projection = encoder.projection
                encoder.projection = nn.Identity()
                encoder.output_shape = (projection.in_features,)
                self.visual_fc = nn.Sequential(OrderedDict([
                    ("projection", projection), *self.visual_fc.named_children(),
                ]))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Policies saved before token caching kept the projection inside the encoder.
        if hasattr(getattr(self, "visual_fc", None), "projection"):
            for name in ("weight", "bias"):
                old_key = prefix + "visual_encoder.projection." + name
                if old_key in state_dict:
                    state_dict[prefix + "visual_fc.projection." + name] = state_dict.pop(old_key)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


@baseline_registry.register_policy
class MyPointNavResNetPolicy(PointNavResNetPolicy):
    """Habitat PointNav policy with transferable visual encoders."""

    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space,
        hidden_size=512,
        num_recurrent_layers=1,
        rnn_type="GRU",
        resnet_baseplanes=32,
        backbone="resnet18",
        normalize_visual_inputs=False,
        force_blind_policy=False,
        policy_config=None,
        aux_loss_config=None,
        fuse_keys: Optional[List[str]] = None,
        **kwargs,
    ):
        valid_backbones = RESNET_BACKBONES + CLIP_BACKBONES + DINO_BACKBONES
        if backbone not in valid_backbones:
            raise ValueError(f"unknown backbone {backbone!r}")
        if policy_config is None:
            discrete_actions = True
            self.action_distribution_type = "categorical"
        else:
            self.action_distribution_type = policy_config.action_distribution_type
            discrete_actions = self.action_distribution_type == "categorical"

        NetPolicy.__init__(
            self,
            TransferNavNet(
                observation_space=observation_space,
                action_space=action_space,
                hidden_size=hidden_size,
                num_recurrent_layers=num_recurrent_layers,
                rnn_type=rnn_type,
                backbone=backbone,
                resnet_baseplanes=resnet_baseplanes,
                normalize_visual_inputs=normalize_visual_inputs,
                fuse_keys=fuse_keys,
                force_blind_policy=force_blind_policy,
                discrete_actions=discrete_actions,
                cca_model_path=getattr(policy_config, "cca_model_path", None),
                high_fid=getattr(policy_config, "high_fid", True),
                pred_model_path=getattr(policy_config, "pred_model_path", None),
            ),
            action_space=action_space,
            policy_config=policy_config,
            aux_loss_config=aux_loss_config,
        )
