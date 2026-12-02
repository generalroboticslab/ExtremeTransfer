"""Data loading, validation metrics, and plotting for the CCA sweep."""

import fcntl
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh
import seaborn as sns
import torch


@contextmanager
def empty_output_dirs(*paths):
    """Claim empty output directories for the duration of a run."""
    with ExitStack() as locks:
        locked = set()
        # Check existing destinations before creating any missing ones.
        for path in sorted(paths, key=lambda p: not os.path.lexists(p)):
            path.mkdir(parents=True, exist_ok=True)
            directory = path.resolve()
            if directory in locked:
                continue
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            locks.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise FileExistsError(f"Another run is using {path}") from error
            if any(path.iterdir()):
                raise FileExistsError(f"Use an empty output directory: {path}")
            locked.add(directory)
        yield


def rlbench_target_views(pairs_dir):
    path = Path(pairs_dir) / "collection.json"
    if not path.exists():
        return []
    collection = json.loads(path.read_text())
    if "rlbench_version" not in collection or collection.get("simulator") == "numpy":
        return []
    views = collection.get("high_fidelity_views", ["front"])
    if views not in (["front"], ["front", "overhead"], ["front", "wrist"]):
        raise ValueError(f"Unsupported RLBench target views: {views}")
    return views


def feature_shards(pairs_dir, encode_mode, model_name, target_views):
    feature_dir = pairs_dir / f"feature_{Path(model_name).name}"
    if Path(model_name).name == "dinov3-base" and not feature_dir.exists():
        feature_dir = pairs_dir / "features"
    domains = ["source", "target"] + ["target_" + view for view in target_views[1:]]
    files = [sorted((feature_dir / encode_mode / domain).glob("*.pt")) for domain in domains]
    if not files[0] or any([p.name for p in paths] != [p.name for p in files[0]] for paths in files[1:]):
        raise ValueError(f"Source and all target views must have matching feature shards under {feature_dir / encode_mode}: {domains}")
    return files


def pool_spatial_features(view, model_name):
    prefix_tokens = 5 if Path(model_name).name.startswith("dinov3-") else 0
    tokens = view.reshape(len(view), 196 + prefix_tokens, -1).float()
    patches = tokens[:, prefix_tokens:].reshape(len(view), 14, 14, -1).permute(0, 3, 1, 2)
    patches = torch.nn.functional.avg_pool2d(patches, 2).permute(0, 2, 3, 1).flatten(1, 2)
    return torch.cat((tokens[:, :prefix_tokens], patches), dim=1).flatten(1)


def load_features(pairs_dir: Path, encode_mode="pool", spatial_pool=False, model_name="dinov3-base") -> tuple[np.ndarray, np.ndarray]:
    if Path(model_name).name.startswith("resnet"):
        encode_mode, spatial_pool = "pool", False
    files = feature_shards(pairs_dir, encode_mode, model_name, rlbench_target_views(pairs_dir))
    source, target = [], []
    for paths in zip(*files):
        # Map shard storage so concatenation does not require a second full copy in RAM.
        views = [torch.load(path, map_location="cpu", weights_only=True, mmap=True) for path in paths]
        if any(len(view) != len(views[0]) for view in views[1:]):
            raise ValueError(f"Source and target-view shard row counts differ: {paths}")
        if spatial_pool:
            views = [pool_spatial_features(view, model_name) for view in views]
        source.append(views[0])
        target.append(torch.cat(views[1:], dim=1) if len(views) > 2 else views[1])
    return tuple(torch.cat(shards).float().numpy() for shards in (source, target))


def rcca_weights(covariance, regularization, components, eps=1e-6):
    """cca_zoo's two-view, pca=False solution using cached equal-width covariances."""
    width = covariance.shape[0] // 2
    cross = covariance[:width, width:]
    identity = np.eye(width)
    inverses = [np.linalg.inv(np.linalg.cholesky(
        (1 - regularization) * block + (regularization + eps) * identity
    )) for block in (covariance[:width, :width], covariance[width:, width:])]
    left, right = inverses
    whitened = left @ cross @ right
    _, vectors = eigh(whitened @ whitened.T, subset_by_index=(width - components, width - 1))
    source = left.T @ vectors[:, ::-1]
    target = right.T @ right @ cross.T @ source
    return [source, target]


def split_scenes(pairs_dir: Path, num_pairs: int):
    """Hold out every occurrence of the last two distinct scenes."""
    scenes = []
    with (pairs_dir / "manifest.jsonl").open() as file:
        for line in file:
            if line.strip():
                scenes.append(json.loads(line)["metadata"]["scene_id"])
    if len(scenes) != num_pairs:
        raise ValueError(f"Manifest has {len(scenes)} rows but features have {num_pairs} pairs")
    latest_first = list(dict.fromkeys(reversed(scenes)))
    held_out = latest_first[:2]
    selected = set(held_out)
    mask = np.array([scene in selected for scene in scenes])
    return np.flatnonzero(~mask), np.flatnonzero(mask), held_out


def normalize_rows(view):
    return view / np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-12)


def retrieval_metrics(source, target):
    similarity = normalize_rows(source) @ normalize_rows(target).T
    expected = np.arange(len(source))
    top_k = min(5, len(source))
    top_matches = np.argpartition(similarity, -top_k, axis=1)[:, -top_k:]
    return {
        "top1": float(np.mean(similarity.argmax(axis=1) == expected)),
        "top5": float(np.mean(np.any(top_matches == expected[:, None], axis=1))),
    }


def projection_metrics(train, validation):
    metrics = retrieval_metrics(*validation)
    for name, views in (("train_score", train), ("eval_score", validation)):
        correlations = np.corrcoef(*views, rowvar=False)
        metrics[name] = float(np.diag(correlations, k=views[0].shape[1]).mean())
    return metrics


def plot_heatmap(config, size, values, num_eval, validation_scenes):
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    accuracy = config.metric in ("top1", "top5")
    scale = 100 if accuracy else 1
    labels = {"top1": "Top-1 retrieval accuracy", "top5": "Top-5 retrieval accuracy",
              "eval_score": "Mean canonical correlation"}
    sns.heatmap(
        values * scale, ax=ax, cmap=sns.light_palette("#f57b56", as_cmap=True), annot=True,
        fmt=".1f" if accuracy else ".3f", annot_kws={"fontsize": 11},
        linewidths=0.5, linecolor="white", square=True,
        xticklabels=[f"{c:g}" for c in config.regularizations], yticklabels=config.components,
        cbar_kws={"label": labels[config.metric] + (" (%)" if accuracy else ""), "shrink": 0.8},
    )
    ax.tick_params(axis="both", length=0, labelrotation=0)
    ax.set(xlabel="Regularization", ylabel="Canonical components",
           title=f"rCCA — {size:,} training pairs; {len(validation_scenes)} held-out scenes "
                 f"({num_eval:,} frames)")
    fig.savefig(config.output_dir / f"heatmap_{size}_{config.metric}.png", dpi=180)
    plt.close(fig)
