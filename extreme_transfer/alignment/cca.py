"""rCCA training sizes, regularizations and components, then inspect retrievals."""

import csv
import json
import pickle
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
import tyro
from cca_zoo.linear import rCCA
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from extreme_transfer.alignment.utils import empty_output_dirs, load_features, normalize_rows, plot_heatmap, projection_metrics, rcca_weights, rlbench_target_views, split_scenes
import matplotlib.pyplot as plt

@dataclass
class Config:
    """Fit regularized CCA projections for source and target features."""

    pairs_dir: Path  # Directory to load features.
    output_dir: Path  # Directory to write results.
    model_name: str = "dinov3-base"
    encode_mode: Literal["pool", "cls", "flatten"] = "flatten"  # ResNet always uses pool.
    train_sizes: tuple[int, ...] = (2_000, 5_000, 10_000, 20_000, 40_000, 80_000, 160_000)
    components: tuple[int, ...] = (32, 64, 128, 256)
    regularizations: tuple[float, ...] = (0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
    shuffle: bool = True
    seed: int = 0
    metric: Literal["top1", "top5", "eval_score"] = "top5"
    threads: int = 16
    num_samples: int = 10

    def __post_init__(self):
        if Path(self.model_name).name.startswith("resnet"):
            self.encode_mode = "pool"


def analyze(config: Config):
    """Evaluate the sweep and save the best 128-component model for each training size."""
    checkpoint_dir = Path("checkpoints/cca_model") / config.output_dir.name
    with empty_output_dirs(config.output_dir, checkpoint_dir):
        return _fit(config, checkpoint_dir)


def _fit(config, checkpoint_dir):
    pca_dimensions = 1024 if config.encode_mode == "flatten" else None
    spatial_pool = config.encode_mode == "flatten" and Path(config.model_name).name.startswith(("dino", "siglip"))
    target_views = rlbench_target_views(config.pairs_dir)
    if target_views:
        print(f"RLBench high-fidelity views, in concatenation order: {target_views}", flush=True)
    print(f"Loading {config.encode_mode} features from {config.pairs_dir}", flush=True)
    source_features, target_features = load_features(config.pairs_dir, config.encode_mode, spatial_pool=spatial_pool, model_name=config.model_name)
    train_indices, validation_indices, validation_scenes = split_scenes(config.pairs_dir, len(source_features))

    assert len(train_indices) >= max(config.train_sizes), (f"{config.train_sizes} configured, only {len(train_indices)} available")

    if config.shuffle:
        train_indices = np.random.default_rng(config.seed).permutation(train_indices)

    metadata = dict(asdict(config), target_views=target_views, pca_dimensions=pca_dimensions, num_eval=len(validation_indices), validation_scenes=validation_scenes, num_train_available=len(train_indices))
    (config.output_dir / "cca_config.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
    print(f"Holding out {len(validation_scenes)} scenes ({len(validation_indices):,} frames); {len(train_indices):,} training frames available", flush=True)

    total_configurations = len(config.train_sizes) * len(config.components) * len(config.regularizations)
    completed_configurations = 0
    with (config.output_dir / "metrics.csv").open("w", newline="") as metrics_file, threadpool_limits(limits=config.threads):
        metrics_writer = None
        with (config.output_dir / "forward_timings.csv").open("w", newline="") as file:
            csv.writer(file).writerow(("num_train", "num_components", "source_input_dim", "target_input_dim",
                                      "forward_source_ms", "forward_target_ms", "forward_passes", "dtype", "threads"))
        for num_train in config.train_sizes:
            prepared = []
            pca_seconds = {}
            for domain, features in (("source", source_features), ("target", target_features)):
                print(f"Preparing n={num_train} {domain} training and validation features", flush=True)
                # Advanced indexing already copies; center without another full-width copy.
                train = features[train_indices[:num_train]]
                mean = train.mean(axis=0)
                train -= mean
                validation = features[validation_indices]
                validation -= mean
                pca = None
                pca_seconds[domain] = 0.0
                if pca_dimensions is not None:
                    print(f"Reducing n={num_train} {domain} to {pca_dimensions} PCA dimensions", flush=True)
                    pca = PCA(n_components=pca_dimensions, svd_solver="randomized", random_state=config.seed)
                    started = time.perf_counter()
                    pca.fit(train)
                    pca_seconds[domain] = time.perf_counter() - started
                    print(f"PCA n={num_train} {domain}: {pca_seconds[domain]:.3f}s", flush=True)
                    train = pca.transform(train)
                    validation = pca.transform(validation)
                    mean = mean + pca.mean_
                prepared.append((train, validation, mean, pca))
                del train, validation, mean, pca
            (source_train, source_validation, source_mean, source_pca), (
                target_train, target_validation, target_mean, target_pca
            ) = prepared
            del prepared
            covariance = None
            covariance_seconds = 0.0
            if pca_dimensions is not None:
                started = time.perf_counter()
                covariance = np.cov(source_train, target_train, rowvar=False)
                covariance_seconds = time.perf_counter() - started

            best_checkpoint = None
            metric_heatmaps = {
                metric: np.empty((len(config.components), len(config.regularizations)))
                for metric in ("top1", "top5", config.metric)
            }
            for regularization_index, regularization in enumerate(config.regularizations):
                for component_index, num_components in enumerate(config.components):
                    print(f"Fitting n={num_train} components={num_components} c={regularization:g}", flush=True)
                    fit_started = time.perf_counter()
                    cca = rCCA(
                        latent_dimensions=num_components, c=regularization,
                        pca=False,
                    )
                    # Solve each count independently for timing; reuse PCA and covariances.
                    if covariance is None:
                        cca.fit([source_train, target_train])
                    else:
                        cca.weights_ = rcca_weights(covariance, regularization, num_components, cca.eps)
                    cca_fit_seconds = time.perf_counter() - fit_started
                    source_train_projected = source_train @ cca.weights_[0]
                    target_train_projected = target_train @ cca.weights_[1]
                    source_validation_projected = source_validation @ cca.weights_[0]
                    target_validation_projected = target_validation @ cca.weights_[1]
                    fit_seconds = time.perf_counter() - fit_started

                    metrics = projection_metrics(
                        [source_train_projected[:, :num_components], target_train_projected[:, :num_components]],
                        [source_validation_projected[:, :num_components], target_validation_projected[:, :num_components]],
                    )
                    metrics_row = dict(
                        num_train=num_train,
                        num_components=num_components,
                        regularization=regularization,
                        num_eval=len(validation_indices),
                        fit_seconds=fit_seconds,
                        pca_source_seconds=pca_seconds["source"],
                        pca_target_seconds=pca_seconds["target"],
                        covariance_seconds=covariance_seconds,
                        cca_fit_seconds=cca_fit_seconds,
                        **metrics,
                    )

                    if num_components == 128 and (
                        best_checkpoint is None or metrics["top5"] > best_checkpoint["info"]["top5"]
                    ):
                        checkpoint_weights = [weight[:, :num_components].copy() for weight in cca.weights_]
                        best_checkpoint = {
                            "weights": checkpoint_weights,
                            "source_mean": source_mean,
                            "target_mean": target_mean,
                            "info": dict(
                                metrics_row,
                                estimator="cca_zoo.linear.rCCA",
                                pca=pca_dimensions is not None,
                                pca_dimensions=pca_dimensions,
                                eps=cca.eps,
                                encode_mode=config.encode_mode,
                                model_name=Path(config.model_name).name,
                                target_views=target_views,
                                spatial_pool=7 if spatial_pool else None,
                                spatial_pool_mode="avg" if spatial_pool else None,
                                validation_split="last_two_scenes",
                                validation_scenes=validation_scenes,
                                shuffle=config.shuffle,
                                seed=config.seed,
                                selection_metric="top5",
                            ),
                        }
                        if config.num_samples and num_train == max(config.train_sizes):
                            retrieval_source = source_validation_projected[:, :num_components].copy()
                            retrieval_target = target_validation_projected[:, :num_components].copy()

                    if metrics_writer is None:
                        metrics_writer = csv.DictWriter(metrics_file, fieldnames=list(metrics_row))
                        metrics_writer.writeheader()
                    metrics_writer.writerow(metrics_row)
                    metrics_file.flush()
                    for metric, heatmap in metric_heatmaps.items():
                        heatmap[component_index, regularization_index] = metrics[metric]
                    completed_configurations += 1
                    print(
                        f"[{completed_configurations}/{total_configurations}] n={num_train} components={num_components} "
                        f"c={regularization:g} {config.metric}={metrics[config.metric]:.4f} "
                        f"rCCA={cca_fit_seconds:.3f}s",
                        flush=True,
                    )
                    del cca, source_train_projected, target_train_projected
                    del source_validation_projected, target_validation_projected

            # Retain the compact run naming without rounding arbitrary sizes into collisions.
            size_label = f"{num_train / 1000:.1f}k" if num_train % 100 == 0 else str(num_train)
            checkpoint_path = checkpoint_dir / f"cca_{size_label}.pkl"
            print(
                f"Saving best 128-dim n={num_train} model: {checkpoint_path} "
                f"(top5={best_checkpoint['info']['top5']:.4f})",
                flush=True,
            )
            if pca_dimensions is not None:
                # Fold only the winner back to the original feature space.
                best_checkpoint["weights"] = [
                    pca.components_.T @ weight
                    for pca, weight in zip((source_pca, target_pca), best_checkpoint["weights"])
                ]
            # Keep average pooling explicit; transformer projectors take 49 patches plus prefix tokens.
            # Time the final 128-dim projector at batch size one, with policy float32 precision.
            # Exclude pooling, composition, and dtype conversion; include centering.
            forward_ms = []
            for features, mean_key, weight in zip(
                (source_features, target_features), ("source_mean", "target_mean"), best_checkpoint["weights"],
            ):
                sample = np.ascontiguousarray(features[validation_indices[:1]], dtype=np.float32)
                mean = np.asarray(best_checkpoint[mean_key], dtype=np.float32)
                weight = np.ascontiguousarray(weight, dtype=np.float32)
                projected = (sample - mean) @ weight  # Warm up before timing.
                started = time.perf_counter()
                for _ in range(500):
                    projected = (sample - mean) @ weight
                forward_ms.append((time.perf_counter() - started) * 1000 / 500)
            del sample, mean, weight, projected
            with (config.output_dir / "forward_timings.csv").open("a", newline="") as file:
                csv.writer(file).writerow((num_train, 128, *(w.shape[0] for w in best_checkpoint["weights"]),
                                          *forward_ms, 500, "float32", config.threads))
            print(f"Final 128-dim projector n={num_train}: source/target={forward_ms[0]:.3f}/{forward_ms[1]:.3f}ms "
                  "(500-pass mean, CPU/NumPy float32)", flush=True)
            with checkpoint_path.open("wb") as checkpoint_file:
                pickle.dump(best_checkpoint, checkpoint_file)
            for metric, heatmap in metric_heatmaps.items():
                plot_heatmap(replace(config, metric=metric), num_train, heatmap, len(validation_indices), validation_scenes)
            del source_train, target_train, source_validation, target_validation
            del source_pca, target_pca, covariance

        if config.num_samples:
            retrieve(config, retrieval_source, retrieval_target, validation_indices)
    return config.output_dir / "metrics.csv"


def retrieve(config, source, target, indices, similarities=None):
    """Inspect the sweep winner without refitting; source=render, target=RGB."""
    with (config.pairs_dir / "manifest.jsonl").open() as manifest_file:
        records = [json.loads(line) for line in manifest_file if line.strip()]

    # Query rows and match rows index the validation arrays; indices maps them to the manifest.
    query_rows = np.random.default_rng(config.seed).choice(len(indices), config.num_samples, replace=False)
    similarities = (normalize_rows(target[query_rows]) @ normalize_rows(source).T
                    if similarities is None else similarities[query_rows])
    # Stable sorting resolves equal scores in manifest order.
    top_match_rows = np.argsort(-similarities, axis=1, kind="stable")[:, :3]
    output_dir = config.output_dir / "retrieval"
    output_dir.mkdir(parents=True, exist_ok=False)
    target_views = rlbench_target_views(config.pairs_dir)

    for sample_number, (query_row, match_rows) in enumerate(zip(query_rows, top_match_rows), 1):
        query_pair_index = int(indices[query_row])
        query_record = records[query_pair_index]
        image_paths = [query_record["target"], query_record["source"]]
        titles = [f"High-fidelity query\nFrame {query_pair_index}", "True low-fidelity pair"]
        if len(target_views) > 1:
            image_paths = [query_record["targets"][view] for view in target_views] + [query_record["source"]]
            titles = [f"High-fidelity query: {view}\nFrame {query_pair_index}" for view in target_views] + ["True low-fidelity pair"]
        for rank, match_row in enumerate(match_rows, 1):
            match_pair_index = int(indices[match_row])
            similarity = float(similarities[sample_number - 1, match_row])
            image_paths.append(records[match_pair_index]["source"])
            match_title = f"Top {rank}: cosine {similarity:.3f}\nFrame {match_pair_index}"
            if match_pair_index == query_pair_index:
                match_title += " (true pair)"
            titles.append(match_title)

        figure, axes = plt.subplots(1, len(image_paths), figsize=(3 * len(image_paths), 3.5), layout="constrained")
        for axis, relative_path, title in zip(axes, image_paths, titles):
            image_path = config.pairs_dir / relative_path
            with Image.open(image_path) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(title, fontsize=10)
            axis.axis("off")
        figure.savefig(output_dir / f"query_{sample_number:02d}_{query_pair_index:06d}_comparison.png", dpi=160)
        plt.close(figure)
    return output_dir


if __name__ == "__main__":
    print(f"Saved sweep metrics: {analyze(tyro.cli(Config))}")
