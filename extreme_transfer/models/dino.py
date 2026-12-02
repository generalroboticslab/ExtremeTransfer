"""Frozen vision encoders and alignment projectors for policy transfer."""

import hashlib
import os
import pickle
from pathlib import Path
from typing import Dict

import torch
from torch import nn
from torchvision.transforms import functional as TF
from transformers import AutoConfig, AutoImageProcessor, AutoModel

DEFAULT_DINO_MODEL = Path(__file__).resolve().parents[2] / "checkpoints/pretrained/dinov3-base"
DINO_BACKBONES = ("dino_base", "dino_cca", "dino_pred")


def _backbone_digest(weights):
    digest = hashlib.sha256()
    for name in sorted(weights):
        tensor = weights[name].detach()
        digest.update(f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode())
        digest.update(tensor.contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return digest.digest()


def _omit_pretrained_backbone(encoder, state_dict, prefix, local_metadata):
    if any(p.requires_grad for p in encoder.model.parameters()):
        return
    weights = encoder.model.state_dict()
    if _backbone_digest(weights) != encoder.pretrained_digest:
        return
    for name in weights:
        del state_dict[prefix + "model." + name]
    state_dict[prefix + "pretrained_sha256"] = torch.tensor(list(encoder.pretrained_digest), dtype=torch.uint8)


class DINOEncoder(nn.Module):
    def __init__(
        self,
        observation_space,
        model_name=DEFAULT_DINO_MODEL,
    ):
        super().__init__()
        self.encode_mode = "flatten"
        self.output_block = None
        self.rgb = "rgb" in observation_space.spaces
        self.depth = "depth" in observation_space.spaces
        self._n_input_channels = 3 * int(self.rgb) + 3 * int(self.depth)
        if self.is_blind:
            return

        model_path = DEFAULT_DINO_MODEL.parent / model_name
        if model_path.is_dir():
            model_name = model_path
        token = os.getenv("HF_TOKEN")
        self.processor = AutoImageProcessor.from_pretrained(model_name, token=token, use_fast=True)
        config = AutoConfig.from_pretrained(model_name, token=token)
        config = getattr(config, "vision_config", config)
        self.model = AutoModel.from_pretrained(model_name, config=config, token=token).eval()
        self.model.requires_grad_(False)
        if config.model_type == "dinov3_vit":
            self.pretrained_digest = _backbone_digest(self.model.state_dict())
            self.register_state_dict_post_hook(_omit_pretrained_backbone)
        self.prefix_tokens = 1 + config.num_register_tokens if config.model_type == "dinov3_vit" else 0
        self.spatial_pool = nn.AvgPool2d(2)
        self.projection = nn.Linear(54 * config.hidden_size, 128) if config.model_type == "dinov3_vit" else nn.Identity()
        self.output_shape = (128,)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        marker = prefix + "pretrained_sha256"
        if marker in state_dict:
            digest = state_dict.pop(marker)
            model_prefix = prefix + "model."
            if any(key.startswith(model_prefix) for key in state_dict):
                raise RuntimeError(f"Checkpoint contains both {marker} and backbone weights")
            weights = self.model.state_dict()
            if digest.tolist() != list(_backbone_digest(weights)):
                raise RuntimeError(f"Pretrained backbone weights do not match checkpoint {marker}")
            state_dict.update((model_prefix + key, value) for key, value in weights.items())
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def train(self, mode=True):
        super().train(mode)
        if not self.is_blind:
            self.model.eval()
        return self

    @property
    def is_blind(self):
        return self._n_input_channels == 0

    def _encode(self, images):
        device = next(self.model.parameters()).device
        inputs = self.processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast(
            device.type,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            enabled=device.type == "cuda",
        ):
            if self.output_block is None:
                outputs = self.model(**inputs)
                tokens = outputs.last_hidden_state
            else:
                outputs = self.model(**inputs, output_hidden_states=True)
                tokens = self.model.norm(outputs.hidden_states[self.output_block])
            if tokens.ndim == 4:
                tokens = tokens.flatten(2).transpose(1, 2)
            if self.encode_mode == "flatten":
                return tokens.flatten(start_dim=1).float()
            if self.encode_mode == "cls":
                return (outputs.pooler_output if self.output_block is None else tokens[:, 0]).flatten(1).float()
            return tokens.mean(dim=1).float()

    def forward(self, observations: Dict[str, torch.Tensor]):
        if self.is_blind:
            return None
        return self.projection(self._features(observations))

    def _features(self, observations):
        if self.is_blind:
            return None
        features = []
        if self.rgb:
            features.append(self._encode(observations["rgb"].permute(0, 3, 1, 2)))
        if self.depth:
            depth = observations["depth"][..., 0]
            depth = torch.stack([depth] * 3, dim=1)
            depth = torch.stack(
                [TF.convert_image_dtype(image, torch.uint8) for image in depth]
            )
            features.append(self._encode(depth))
        features = sum(features) / len(features)
        if self.spatial_pool is not None:
            tokens = features.reshape(len(features), 196 + self.prefix_tokens, -1)
            patches = tokens[:, self.prefix_tokens:].reshape(len(tokens), 14, 14, -1).permute(0, 3, 1, 2)
            patches = self.spatial_pool(patches).permute(0, 2, 3, 1).flatten(1, 2)
            features = torch.cat((tokens[:, :self.prefix_tokens], patches), dim=1).flatten(1)
        return features


class DINOPredEncoder(DINOEncoder):
    def __init__(self, observation_space, checkpoint=None, high_fid=True, model_name=DEFAULT_DINO_MODEL):
        if not checkpoint:
            raise ValueError("pred_model_path is required for dino_pred training and deployment")
        super().__init__(observation_space, model_name)
        if self.is_blind:
            return
        self.source_width = self.projection.in_features
        self.input_views = []
        self.high_fid = False
        self.load_projection(checkpoint, high_fid)

    def load_projection(self, checkpoint, high_fid):
        if not checkpoint:
            raise ValueError("pred_model_path is required for dino_pred training and deployment")
        with open(checkpoint, "rb") as file:
            state = pickle.load(file)
        info = state["info"]
        method = info["method"]
        if method not in ("ridge_reg", "procrustes", "relative_rep"):
            raise ValueError(f"Unsupported predictive method: {method}")
        if (info["model_name"] != DEFAULT_DINO_MODEL.name or info["encode_mode"] != "flatten"
                or info.get("spatial_pool_mode") != "avg"):
            raise ValueError("dino_pred requires dinov3-base flattened features with 2x2 average patch pooling")
        views = info.get("target_views", [])
        if views not in ([], ["front"], ["front", "overhead"], ["front", "wrist"]):
            raise ValueError(f"Unsupported predictive target views: {views}")
        device = next(self.model.parameters()).device
        buffers = {}
        widths = {}
        for domain, raw_width in (("source", self.source_width), ("target", self.source_width * max(1, len(views)))):
            mean = torch.as_tensor(state[domain + "_mean"], dtype=torch.float32, device=device)
            if mean.shape != (raw_width,) or not torch.isfinite(mean).all():
                raise ValueError(f"Invalid {domain} predictive mean; expected {raw_width} features")
            components = state[domain + "_components"]
            if components is not None:
                components = torch.as_tensor(components, dtype=torch.float32, device=device)
                if components.ndim != 2 or components.shape[1] != raw_width or not torch.isfinite(components).all():
                    raise ValueError(f"Invalid {domain} predictive PCA components")
            buffers[domain + "_mean"], buffers[domain + "_components"] = mean, components
            widths[domain] = raw_width if components is None else components.shape[0]
        if method == "relative_rep":
            for domain in ("source", "target"):
                anchors = torch.as_tensor(state[domain + "_anchors"], dtype=torch.float32, device=device)
                if anchors.ndim != 2 or anchors.shape[1] != widths[domain] or not torch.isfinite(anchors).all():
                    raise ValueError(f"Invalid {domain} relative anchors")
                buffers[domain + "_anchors"] = nn.functional.normalize(anchors, dim=1, eps=1e-12)
            count = len(buffers["source_anchors"])
            if count < 1 or len(buffers["target_anchors"]) != count:
                raise ValueError("Source and target must have the same number of paired anchors")
            representation_width = count
        else:
            weight = torch.as_tensor(state["weight"], dtype=torch.float32, device=device)
            if weight.shape != (widths["target"], widths["source"]) or not torch.isfinite(weight).all():
                raise ValueError("Predictive weight must map target PCA coordinates to source PCA coordinates")
            buffers["weight"] = weight
            representation_width = widths["source"]
        if not hasattr(self, "method"):
            self.projection = nn.Linear(representation_width, 128).to(device)
        elif ((self.method == "relative_rep") != (method == "relative_rep")
              or self.representation_width != representation_width):
            raise ValueError("Predictive artifact must match the policy's training representation")
        self.representation_width = representation_width
        for name, value in buffers.items():
            self.register_buffer(name, value, persistent=False)
        self.method, self.high_fid = method, high_fid
        self.input_views = views if high_fid else []

    def forward(self, observations):
        if self.is_blind:
            return None
        with torch.no_grad():
            if len(self.input_views) > 1:
                rgb = observations["rgb"]
                if self.depth or rgb.ndim != 5 or rgb.shape[1] != len(self.input_views):
                    raise ValueError(f"Predictive encoder requires RGB shaped (batch, {len(self.input_views)}, height, width, 3) in {self.input_views} order")
                features = torch.cat([self._features({"rgb": rgb[:, index]})
                                      for index in range(len(self.input_views))], dim=1)
            else:
                features = self._features(observations)
            domain = "target" if self.high_fid else "source"
            features = features - getattr(self, domain + "_mean")
            components = getattr(self, domain + "_components")
            if components is not None:
                features = features @ components.T
            if self.method == "relative_rep":
                features = nn.functional.normalize(features, dim=1, eps=1e-12) @ getattr(self, domain + "_anchors").T
            elif self.high_fid:
                features = features @ self.weight
        return self.projection(features)


class DINOCCAEncoder(DINOEncoder):
    def __init__(self, observation_space, checkpoint: str, high_fid=True, model_name=DEFAULT_DINO_MODEL):
        if not checkpoint:
            raise ValueError("cca_model_path is required when backbone is dino_cca")
        with open(checkpoint, "rb") as file:
            state = pickle.load(file)
        info = state.get("info", {})
        encode_mode = info.get("encode_mode", "pool")
        if encode_mode not in ("pool", "cls", "flatten"):
            raise ValueError(f"Unsupported CCA encode_mode: {encode_mode}")
        super().__init__(observation_space, model_name=info.get("model_name", model_name))
        self.projection = nn.Identity()
        self.encode_mode = encode_mode
        # Older checkpoints already include pooling in their projection weights.
        self.spatial_pool = nn.AvgPool2d(2) if info.get("spatial_pool_mode") == "avg" else None
        self._set_projection(state, high_fid)

    def load_projection(self, checkpoint, high_fid):
        with open(checkpoint, "rb") as file:
            self._set_projection(pickle.load(file), high_fid)

    def _set_projection(self, state, high_fid):
        source_mean = state.get("source_mean", state.get("2d_mean"))
        target_mean = state.get("target_mean", state.get("3d_mean"))
        if source_mean is None or target_mean is None:
            raise ValueError("CCA checkpoint has no source/target feature means")
        weights = state.get("weights")
        if weights is None:
            weights = state["cca_model"].weights_
        index = int(high_fid)
        if hasattr(self, "weight") and weights[index].shape[1] != self.weight.shape[1]:
            raise ValueError("Source and target CCA projections must have matching output dimensions")
        self.input_views = state.get("info", {}).get("target_views", []) if high_fid else []
        if self.input_views not in ([], ["front"], ["front", "overhead"], ["front", "wrist"]):
            raise ValueError(f"Unsupported CCA target views: {self.input_views}")
        self.register_buffer(
            "mean",
            torch.from_numpy(target_mean if high_fid else source_mean).float(),
            persistent=False,
        )
        self.register_buffer("weight", torch.from_numpy(weights[index]).float(), persistent=False)
        self.output_shape = (self.weight.shape[1],)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Legacy policy checkpoints contain projections; the CCA artifact owns them.
        state_dict.pop(prefix + "mean", None)
        state_dict.pop(prefix + "weight", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, observations: Dict[str, torch.Tensor]):
        with torch.no_grad():
            if len(self.input_views) > 1:
                rgb = observations["rgb"]
                if self.depth or rgb.ndim != 5 or rgb.shape[1] != len(self.input_views):
                    raise ValueError(f"CCA requires RGB shaped (batch, {len(self.input_views)}, height, width, 3) in {self.input_views} order")
                views = []
                for index in range(len(self.input_views)):
                    views.append(super().forward({"rgb": rgb[:, index]}))
                features = torch.cat(views, dim=1)
            else:
                features = super().forward(observations)
            return (features - self.mean) @ self.weight
