"""Fit target-to-source predictors or paired cosine-anchor representations."""

import csv
import hashlib
import json
import pickle
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import tyro

from extreme_transfer.alignment.cca import retrieve
from extreme_transfer.alignment.utils import load_features, normalize_rows, projection_metrics, rlbench_target_views, split_scenes


@dataclass
class Config:
    pairs_dir: Path
    output_dir: Path
    method: Literal["ridge_reg", "procrustes", "relative_rep"]
    model_name: str = "dinov3-base"
    encode_mode: Literal["pool", "cls", "flatten"] = "flatten"
    train_sizes: tuple[int, ...] = (2000, 5000, 10_000, 20_000, 40_000, 80_000, 160_000,)
    regularizations: tuple[float, ...] = (0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
    shuffle: bool = True
    seed: int = 0
    metric: Literal["top1", "top5", "eval_score"] = "top5"
    threads: int = 16
    num_samples: int = 10

    def __post_init__(self):
        if Path(self.model_name).name.startswith("resnet"):
            self.encode_mode = "pool"
        if self.method not in ("ridge_reg", "procrustes", "relative_rep"):
            raise ValueError(f"Unknown predictive method: {self.method}")
        if not self.train_sizes or min(self.train_sizes) < 2 or len(set(self.train_sizes)) != len(self.train_sizes):
            raise ValueError("train_sizes must contain distinct counts of at least two pairs")
        if not self.regularizations or any(not np.isfinite(c) or c < 0 for c in self.regularizations):
            raise ValueError("regularizations must be finite and nonnegative")
        if self.threads < 1 or self.num_samples < 0:
            raise ValueError("threads must be positive and num_samples nonnegative")


def fit_linear(source, target, method, regularization=0.0):
    """Fit centered pairs: ||target @ W - source||_F^2 / n + lambda ||W||_F^2."""
    source, target = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or len(source) != len(target) or len(source) < 2:
        raise ValueError("Expected paired source/target matrices with at least two rows")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Training features must be finite")
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be finite and nonnegative")
    if method == "ridge_reg":
        return Ridge(alpha=len(target) * regularization, fit_intercept=False, solver="svd").fit(target, source).coef_.T
    if method == "procrustes":
        if regularization != 0 or source.shape[1] != target.shape[1]:
            raise ValueError("Orthogonal Procrustes requires equal widths and no regularization")
        return orthogonal_procrustes(target, source)[0]
    raise ValueError(f"Not a linear predictor: {method}")


def relative_features(features, anchors):
    return normalize_rows(features) @ normalize_rows(anchors).T


def relative_correlation(source, target, source_anchors, target_anchors):
    source, target = [normalize_rows(view.astype(np.float64)) for view in (source, target)]
    source -= source.mean(axis=0)
    target -= target.mean(axis=0)
    source_anchors, target_anchors = [normalize_rows(view.astype(np.float64))
                                     for view in (source_anchors, target_anchors)]
    covariance = np.sum((source_anchors @ (source.T @ target)) * target_anchors, axis=1)
    source_variance = np.sum((source_anchors @ (source.T @ source)) * source_anchors, axis=1)
    target_variance = np.sum((target_anchors @ (target.T @ target)) * target_anchors, axis=1)
    denominator = np.sqrt(np.maximum(source_variance, 0) * np.maximum(target_variance, 0))
    correlations = np.divide(covariance, denominator, out=np.full_like(covariance, np.nan), where=denominator > 0)
    return float(np.clip(correlations, -1, 1).mean())


def relative_similarity(source, target, source_anchors, target_anchors):
    """Cosine retrieval in anchor space without materializing samples x anchors."""
    source, target, source_anchors, target_anchors = [normalize_rows(view.astype(np.float64))
        for view in (source, target, source_anchors, target_anchors)]
    source_norm = np.sqrt(np.maximum(np.sum((source @ (source_anchors.T @ source_anchors)) * source, axis=1), 0))
    target_norm = np.sqrt(np.maximum(np.sum((target @ (target_anchors.T @ target_anchors)) * target, axis=1), 0))
    similarity = source @ (source_anchors.T @ target_anchors) @ target.T
    return similarity / np.maximum(source_norm[:, None], 1e-12) / np.maximum(target_norm[None, :], 1e-12)


def analyze(config: Config):
    pca_dimensions = 1024 if config.encode_mode == "flatten" else None
    spatial_pool = config.encode_mode == "flatten" and Path(config.model_name).name.startswith(("dino", "siglip"))
    target_views = rlbench_target_views(config.pairs_dir)
    print(f"Loading {config.encode_mode} features from {config.pairs_dir}", flush=True)
    source_features, target_features = load_features(
        config.pairs_dir, config.encode_mode, spatial_pool=spatial_pool, model_name=config.model_name)
    train_indices, validation_indices, validation_scenes = split_scenes(config.pairs_dir, len(source_features))
    if len(target_features) != len(source_features) or len(train_indices) < max(config.train_sizes):
        raise ValueError("Not enough paired training features for the requested train_sizes")
    if len(validation_indices) < max(2, config.num_samples):
        raise ValueError("Holdout needs at least two pairs and enough rows for num_samples")
    if pca_dimensions is not None and min(*config.train_sizes, source_features.shape[1], target_features.shape[1]) < pca_dimensions:
        raise ValueError("Flattened features require at least 1024 training rows and 1024 features per domain")
    if config.shuffle:
        train_indices = np.random.default_rng(config.seed).permutation(train_indices)

    checkpoint_dir = Path(f"checkpoints/{config.method}_model") / config.output_dir.name
    checkpoint_paths = []
    for size in config.train_sizes:
        label = f"{size / 1000:.1f}k" if size % 100 == 0 else str(size)
        checkpoint_paths.append(checkpoint_dir / f"{config.method}_{label}.pkl")
    if (config.output_dir / "metrics.csv").exists() or any(path.exists() for path in checkpoint_paths):
        raise FileExistsError("Choose a new output_dir; sweep results or checkpoints already exist")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    revision = None
    if (repo / ".git").exists():
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    metadata = dict(asdict(config), pairs_dir=str(config.pairs_dir.resolve()), target_views=target_views,
                    pca_dimensions=pca_dimensions, num_eval=len(validation_indices),
                    validation_split="last_two_scenes", validation_scenes=validation_scenes,
                    num_train_available=len(train_indices), selection_metric="top5",
                    ridge_objective="squared_frobenius_error / num_train + lambda * squared_frobenius_weight",
                    manifest_sha256=hashlib.sha256((config.pairs_dir / "manifest.jsonl").read_bytes()).hexdigest(),
                    implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    code_revision=revision)
    (config.output_dir / f"{config.method}_config.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
    print(f"Holding out {len(validation_scenes)} scenes ({len(validation_indices):,} frames)", flush=True)
    with (config.output_dir / "metrics.csv").open("w", newline="") as file, threadpool_limits(limits=config.threads):
        writer = None
        for num_train, checkpoint_path in zip(config.train_sizes, checkpoint_paths):
            prepared = []
            preparation_started = time.perf_counter()
            for features in (source_features, target_features):
                train = features[train_indices[:num_train]]
                mean = train.mean(axis=0)
                train -= mean
                validation = features[validation_indices] - mean
                if not np.isfinite(mean).all() or not np.isfinite(validation).all():
                    raise ValueError("Training and validation features must be finite")
                components = None
                if pca_dimensions is not None:
                    pca = PCA(n_components=pca_dimensions, svd_solver="randomized", random_state=config.seed, whiten=False)
                    pca.fit(train)
                    train, validation = pca.transform(train), pca.transform(validation)
                    mean = mean + pca.mean_
                    components = pca.components_
                prepared.append((train, validation, mean, components))
            (source_train, source_validation, source_mean, source_components), (
                target_train, target_validation, target_mean, target_components) = prepared
            preparation_seconds = time.perf_counter() - preparation_started
            regularizations = config.regularizations if config.method == "ridge_reg" else (0.0,)
            best = None
            for regularization in regularizations:
                started = time.perf_counter()
                state = dict(source_mean=source_mean, target_mean=target_mean,
                             source_components=source_components, target_components=target_components)
                if config.method == "relative_rep":
                    state.update(source_anchors=normalize_rows(source_train),
                                 target_anchors=normalize_rows(target_train),
                                 anchor_indices=train_indices[:num_train].copy())
                    fit_seconds = time.perf_counter() - started
                    anchors = state["source_anchors"], state["target_anchors"]
                    similarity = relative_similarity(source_validation, target_validation, *anchors)
                    expected = np.arange(len(similarity))
                    top_matches = np.argpartition(similarity, -min(5, len(similarity)), axis=1)[:, -min(5, len(similarity)):]
                    metrics = dict(top1=float(np.mean(similarity.argmax(axis=1) == expected)),
                                   top5=float(np.mean(np.any(top_matches == expected[:, None], axis=1))),
                                   train_score=relative_correlation(source_train, target_train, *anchors),
                                   eval_score=relative_correlation(source_validation, target_validation, *anchors))
                else:
                    state["weight"] = fit_linear(source_train, target_train, config.method, regularization)
                    train_pair = [source_train, target_train @ state["weight"]]
                    validation_pair = [source_validation, target_validation @ state["weight"]]
                    fit_seconds = time.perf_counter() - started
                    metrics = projection_metrics(train_pair, validation_pair)
                row = dict(num_train=num_train, method=config.method, regularization=regularization,
                           num_eval=len(validation_indices), preparation_seconds=preparation_seconds,
                           fit_seconds=fit_seconds, **metrics)
                if best is None or row["top5"] > best["info"]["top5"]:
                    state["info"] = dict(metadata, **{key: value for key, value in row.items() if key not in metadata})
                    state["info"].update(regularization=regularization, model_name=Path(config.model_name).name,
                                         estimator={"ridge_reg": "sklearn.linear_model.Ridge",
                                                    "procrustes": "scipy.linalg.orthogonal_procrustes",
                                                    "relative_rep": "paired_pca_cosine_anchors"}[config.method],
                                         ridge_alpha=num_train * regularization if config.method == "ridge_reg" else None,
                                         spatial_pool=7 if spatial_pool else None,
                                         spatial_pool_mode="avg" if spatial_pool else None,
                                         metric_space="cosine_anchors" if config.method == "relative_rep" else "centered_source",
                                         num_anchors=num_train if config.method == "relative_rep" else None,
                                         normalization_epsilon=1e-12)
                    best = state
                    if config.num_samples and num_train == max(config.train_sizes):
                        retrieval_source = retrieval_target = retrieval_similarity = None
                        if config.method == "relative_rep":
                            retrieval_similarity = similarity.T.copy()
                        else:
                            retrieval_source, retrieval_target = [view.copy() for view in validation_pair]
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                print(f"n={num_train} {config.method} lambda={regularization:g} "
                      f"{config.metric}={row[config.metric]:.4f}", flush=True)
            with checkpoint_path.open("xb") as checkpoint_file:
                pickle.dump(best, checkpoint_file)
            print(f"Saved {checkpoint_path} (top5={best['info']['top5']:.4f})", flush=True)
        if config.num_samples:
            retrieve(config, retrieval_source, retrieval_target, validation_indices, similarities=retrieval_similarity)
    return config.output_dir / "metrics.csv"


if __name__ == "__main__":
    print(f"Saved sweep metrics: {analyze(tyro.cli(Config))}")
