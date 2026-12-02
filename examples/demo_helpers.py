"""Setup, rollouts, and figures for the ObjectNav notebook."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import gzip
import hashlib
from io import StringIO
from itertools import groupby
import json
import logging
import os
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryFile
from types import SimpleNamespace
from zipfile import ZipFile


EPISODES = Path(__file__).parent / "episodes"
WORK = Path("data/demo")
PAIRS = WORK / "pairs"
DIRECT_POLICY = WORK / "direct.pth"
ALIGNED_POLICY = WORK / "aligned.pth"
CCA = Path("checkpoints/cca_model/objectnav-demo/cca_5.0k.pkl")
ACTIONS = ("stop", "forward", "left", "right")
FIDELITIES = ("Low fidelity", "High fidelity")
COLORS = ("#0571B0", "#91A69E")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_assets(token):
    from IPython.display import ProgressBar
    from IPython.utils.capture import capture_output
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The ObjectNav notebook requires a CUDA GPU visible to the local Jupyter kernel.")
    os.environ.setdefault("MAGNUM_LOG", "quiet")
    os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
    os.environ.setdefault("HABITAT_LAB_LOG", str(logging.WARNING))
    work = WORK
    work.mkdir(parents=True, exist_ok=True)
    progress = ProgressBar(5)
    progress.display()
    with capture_output():
        import gdown
        from huggingface_hub import hf_hub_download, snapshot_download

        snapshot_download("facebook/dinov3-vitb16-pretrain-lvd1689m",
                          revision="5931719e67bbdb9737e363e781fb0c67687896bc",
                          allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
                          local_dir="checkpoints/pretrained/dinov3-base", token=token)
    progress.progress += 1
    with capture_output():
        archive = hf_hub_download("GeneralRoboticsLab/ExtremeTransfer-ObjectNav-Pairs-160K",
                                  "objectnav-pairs-5k.zip", repo_type="dataset", local_dir=work, token=token)
    if sha256(archive) != "aed25173588c148e18728ab654570730b29622ffb16b40d96269eb4f6ca2650f":
        raise ValueError("Unexpected 5K archive")
    with ZipFile(archive) as images:
        images.extractall(work)
    progress.progress += 1
    for name, file_id, expected in [
        ("direct", "1Iqt2Aoi-oATFHWxlwZytO2W7NqyK98Z6", "965e92c198e06f77ebb65dc72c092ca773d8fefc98602b82a56bbafa8f636223"),
        ("aligned", "1pH51W0Sm8zNksQ5ULC5IaEUSZVxxP9os", "22156acc4bc41663628b6db1356ad2d7002fa67ae3948e73eeec926fc555ee90"),
    ]:
        path = work / f"{name}.pth"
        if not path.exists() or sha256(path) != expected:
            temporary = path.with_suffix(".part")
            gdown.download(id=file_id, output=str(temporary), quiet=True)
            if sha256(temporary) != expected:
                raise ValueError(f"Unexpected {name} checkpoint")
            temporary.replace(path)
        progress.progress += 1
    habitat = subprocess.run([sys.executable, "-m", "habitat_sim.utils.datasets_download",
                              "--uids", "hm3d_example", "--data-path", str((work / "habitat").resolve()) + "/",
                              "--no-replace"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if habitat.returncode:
        detail = "\n".join(habitat.stdout.splitlines()[-10:])
        raise RuntimeError(f"Habitat download failed (exit {habitat.returncode}):\n{detail}")
    progress.progress += 1


@contextmanager
def _filter_plugin_notices():
    with TemporaryFile() as captured, os.fdopen(os.dup(2), "wb") as stderr:
        os.dup2(captured.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(stderr.fileno(), 2)
            captured.seek(0)
            for line in captured:
                if not line.startswith(b"PluginManager::Manager: duplicate static plugin "):
                    sys.stderr.write(line.decode(errors="replace"))


def load_policy(checkpoint, projector=None, high_fid=False):
    with redirect_stderr(StringIO()):
        from gym import spaces
    import numpy as np
    import torch
    with _filter_plugin_notices():
        from extreme_transfer.models.policy import MyPointNavResNetPolicy

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = saved["source_config"]["habitat_baselines"]["rl"]
    backbone = cfg["ddppo"]["backbone"]
    if (backbone == "dino_cca") != (projector is not None):
        raise ValueError(f"{backbone} requires its matching visual representation")
    obs_space = spaces.Dict({
        "rgb": spaces.Box(0, 255, (256, 256, 3), dtype=np.uint8),
        "objectgoal": spaces.Box(0, 5, (1,), dtype=np.int64),
        "gps": spaces.Box(-np.inf, np.inf, (2,), dtype=np.float32),
        "compass": spaces.Box(-np.pi, np.pi, (1,), dtype=np.float32),
    })
    policy = MyPointNavResNetPolicy(
        obs_space, spaces.Discrete(4), backbone=backbone,
        hidden_size=cfg["ppo"]["hidden_size"], rnn_type=cfg["ddppo"]["rnn_type"],
        num_recurrent_layers=cfg["ddppo"]["num_recurrent_layers"],
        policy_config=SimpleNamespace(action_distribution_type="categorical",
                                      cca_model_path=projector, high_fid=high_fid),
    )
    policy.load_state_dict(saved["state_dict"], strict=True)
    return policy.eval().requires_grad_(False).to("cuda")


@contextmanager
def source_environment(episode_path):
    from extreme_transfer.tasks.objectnav.env import ObjectNav2D

    episode = json.loads(episode_path.read_text())
    with redirect_stdout(StringIO()):
        env = ObjectNav2D(house_dir=(episode_path.parent / episode["house"]).parent)
    with env:
        yield env, episode["seed"]
        assert env.goal_type == episode["goal"] and env.start_pos.tolist() == episode["start_position"]


def habitat_environment(episode_path):
    import habitat
    from habitat.config import read_write
    from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
    from extreme_transfer.integrations.run import ObjectNavSim  # registers the HM3D-v2 navmesh

    spec = json.loads(episode_path.read_text())
    scene_root = WORK / "habitat/scene_datasets/hm3d/example"
    with gzip.open(episode_path.parent / spec["goal_file"], "rt") as stream:
        goals = json.load(stream)
    category = spec["object_category"]
    scene = scene_root / spec["scene"]
    episode = dict(episode_id="0", scene_id=str(scene), object_category=category,
                   scene_dataset_config=str(scene_root / "hm3d_annotated_example_basis.scene_dataset_config.json"),
                   start_position=spec["start_position"], start_rotation=spec["start_rotation"], goals=[])
    dataset = ObjectNavDatasetV1()
    dataset.from_json(json.dumps(dict(
        episodes=[episode], goals_by_category={f"{scene.name}_{category}": goals},
        category_to_task_category_id=spec["category_ids"],
        category_to_scene_annotation_category_id=spec["category_ids"],
    )))
    cfg = habitat.get_config("benchmark/nav/objectnav/objectnav_hm3d.yaml")
    with read_write(cfg):
        cfg.habitat.simulator.type = "ObjectNavSim-v0"
        del cfg.habitat.simulator.agents.main_agent.sim_sensors["depth_sensor"]
        del cfg.habitat.task.actions["look_up"]
        del cfg.habitat.task.actions["look_down"]
    with _filter_plugin_notices():
        return habitat.Env(cfg, dataset=dataset)


def evaluate_episode(policy, env, *, record_to, source_seed=None, max_steps=500):
    """Run the policy one action at a time and record its observations."""
    from habitat_baselines.common.obs_transformers import CenterCropper, ResizeShortestEdge
    import imageio.v2 as imageio
    import torch

    with torch.inference_mode():
        target = source_seed is None
        environment = "Habitat" if target else "the symbolic ObjectNav environment"
        print(f"Rolling out the policy in {environment}.", flush=True)
        obs = env.reset() if target else env.reset(seed=source_seed)
        hidden = torch.zeros(1, *policy.hidden_state_shape, device="cuda")
        previous = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        mask = torch.zeros(1, 1, dtype=torch.bool, device="cuda")
        resize, crop = ResizeShortestEdge(256), CenterCropper(256)
        if record_to is not None:
            writer = imageio.get_writer(str(record_to), fps=8, codec="libx264")
        try:
            for step in range(1, max_steps + 1):
                inputs = {k: torch.as_tensor(v, device="cuda").unsqueeze(0) for k, v in obs.items()}
                if target:
                    inputs = crop(resize(inputs))
                if record_to is not None:
                    writer.append_data(inputs["rgb"][0].cpu().numpy())
                decision = policy.act(inputs, hidden, previous, mask, deterministic=True)
                hidden, previous = decision.rnn_hidden_states, decision.actions
                mask.fill_(True)
                action = previous.item()
                if target:
                    obs = env.step(action)
                    done = env.episode_over
                else:
                    obs, _, done, info = env.step(action)
                if done:
                    break
        finally:
            if record_to is not None:
                writer.close()
        if target:
            metrics = env.get_metrics()
            success, spl = bool(metrics["success"]), float(metrics["spl"])
        else:
            success = bool(info["success"])
            spl = float(info["spl_ratio"]) if success else 0.0
        print(f"success={success}  SPL={spl:.4f}  steps={step}", flush=True)
        return success, spl, step


def _notebook_figure(fig, filename, dpi):
    from IPython.display import Image
    import matplotlib.pyplot as plt

    path = WORK / filename
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return Image(filename=str(path))


def show_training_pair(source, target):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(6, 3), layout="constrained")
    for ax, image, label in zip(axes, (source, target), ("Abstract map", "Habitat RGB")):
        ax.imshow(image, interpolation="nearest")
        ax.set_title(label)
        ax.set_axis_off()
    return _notebook_figure(fig, "training-pair.png", dpi=150)


def save_projectors(means, weights, cca, pca, heldout_scenes):
    info = dict(model_name="dinov3-base", encode_mode="flatten", spatial_pool_mode="avg",
                spatial_pool=7, target_views=[], estimator="cca_zoo.linear.rCCA", pca=True,
                num_train=cca.n_samples_, num_components=cca.latent_dimensions,
                regularization=cca.c[0], eps=cca.eps, pca_dimensions=pca.n_components_,
                seed=pca.random_state, shuffle=False, validation_split="last_two_scenes",
                validation_scenes=heldout_scenes)
    CCA.parent.mkdir(parents=True, exist_ok=True)
    with CCA.open("wb") as stream:
        pickle.dump(dict(source_mean=means[0], target_mean=means[1], weights=weights, info=info), stream)


def trajectory_indices(records, validation, scenes, length=24):
    """Take the first consecutive trajectory of sufficient length in each holdout scene."""
    import numpy as np

    selected = []
    for scene in scenes:
        rows = [i for i in validation if records[i]["metadata"]["scene_id"] == scene]
        # Collection steps can jump between workers, even within the same episode.
        groups = groupby(enumerate(rows), key=lambda row: (
            records[row[1]]["episode_id"], records[row[1]]["step"] - row[0]))
        for _, group in groups:
            run = [idx for _, idx in group]
            if len(run) >= length:
                selected.extend(run[:length])
                break
        else:
            raise ValueError(f"No consecutive {length}-frame trajectory in {scene}")
    return np.asarray(selected)


def heldout_trajectories(pairs=PAIRS, length=24):
    """Load trajectories from feature shards produced by the release encoder."""
    import numpy as np
    import torch
    from extreme_transfer.alignment.utils import pool_spatial_features, split_scenes

    with (pairs / "manifest.jsonl").open() as stream:
        records = [json.loads(line) for line in stream]
    _, validation, scenes = split_scenes(pairs, len(records))
    selected = trajectory_indices(records, validation, scenes, length)
    features = []
    for domain in ("source", "target"):
        folder = pairs / "feature_dinov3-base/flatten" / domain
        data = torch.empty(len(selected), 54 * 768)
        offset = 0
        for path in sorted(folder.glob("*.pt")):
            shard = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            take = np.flatnonzero((offset <= selected) & (selected < offset + len(shard)))
            if len(take):
                data[take] = pool_spatial_features(shard[selected[take] - offset], "dinov3-base")
            offset += len(shard)
        if offset != len(records):
            raise ValueError(f"Missing {domain} features for manifest")
        features.append(data)
    return [records[i] for i in selected], features


def action_probabilities(policy, visual, goal_ids):
    """Compare visual inputs with identical reset memory, GPS, compass and goal."""
    import torch

    with torch.inference_mode():
        n = len(visual)
        obs = dict(visual_features=torch.as_tensor(visual, device="cuda"), gps=torch.zeros(n, 2, device="cuda"),
                   compass=torch.zeros(n, 1, device="cuda"),
                   objectgoal=torch.tensor(goal_ids, device="cuda").reshape(n, 1))
        hidden = torch.zeros(n, *policy.hidden_state_shape, device="cuda")
        previous = torch.zeros(n, 1, dtype=torch.long, device="cuda")
        embedding, _, _ = policy.net(obs, hidden, previous, previous.bool())
        return policy.action_distribution(embedding).probs.cpu().numpy()


def plot_trajectories(records, raw, aligned):
    import numpy as np
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, svd_solver="full")
    before = np.split(pca.fit_transform(np.concatenate(raw)), 2)
    after = [view[:, :2] for view in aligned]
    length = sum(r["metadata"]["scene_id"] == records[0]["metadata"]["scene_id"] for r in records)
    fig = trajectory_figure(records, length, before, after, pca.explained_variance_ratio_)
    return _notebook_figure(fig, "trajectories.png", dpi=200)


def goal_ids(records):
    categories = json.loads((EPISODES / "target.json").read_text())["category_ids"]
    return [categories[r["metadata"]["object_goal"]] for r in records]


def plot_actions(records, direct, aligned):
    import numpy as np

    probabilities = (direct, aligned)
    distances = [np.abs(source - target).sum(axis=1) / 2 for source, target in probabilities]
    i = int(np.argmax(distances[0] - distances[1]))
    fig = action_figure(PAIRS, records, probabilities, distances, i, ACTIONS)
    return _notebook_figure(fig, "decisions.png", dpi=300)


def trajectory_figure(records, length, before, after, variance):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    count = len(records) // length
    fig, axes = plt.subplots(2, count, squeeze=False, figsize=(3.8 * count, 7.3),
                             layout="constrained")
    for row, (stage, views, labels) in enumerate([
        ("Before CCA", before, [f"PC{i + 1} ({v:.1%})" for i, v in enumerate(variance)]),
        ("After CCA", after, ("CCA1", "CCA2")),
    ]):
        points = np.concatenate(views)
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) / 2
        radius = 0.55 * max((high - low).max(), 1e-6)
        for episode, ax in enumerate(axes[row]):
            start = episode * length
            record = records[start]
            source, target = [view[start:start + length] for view in views]
            paired = np.linspace(0, length - 1, min(6, length), dtype=int)
            ax.add_collection(LineCollection(
                np.stack((source[paired], target[paired]), axis=1), colors="#AFB8C2",
                linewidths=.65, alpha=.55, linestyles="dotted", zorder=2))
            for coords, color in zip((source, target), COLORS):
                base = np.array(to_rgb(color))
                time = np.linspace(0, 1, len(coords))[:, None]
                shades = (base * (1 - .25 * np.maximum(2 * time - 1, 0))
                          + (1 - base) * .50 * np.maximum(1 - 2 * time, 0))
                ax.add_collection(LineCollection(
                    np.stack((coords[:-1], coords[1:]), axis=1), colors=(shades[:-1] + shades[1:]) / 2,
                    linewidths=2.5, alpha=.85, capstyle="round", joinstyle="round", zorder=3))
                ax.scatter(*coords.T, s=12, c=shades, edgecolors="white", linewidths=.3, alpha=.9, zorder=4)
                ax.scatter(*coords[0], s=51, facecolor="white", edgecolor=shades[0], linewidth=1.5, zorder=5)
                ax.scatter(*coords[-1], s=39, marker="D", color=shades[-1], edgecolor="white", linewidth=.7, zorder=6)
            ax.set(xlim=(center[0] - radius, center[0] + radius),
                   ylim=(center[1] - radius, center[1] + radius), aspect="equal",
                   xlabel=labels[0], ylabel=labels[1])
            ax.set_title(f"{stage} · Episode {record['episode_id']}", loc="left",
                         fontsize=11, fontweight="semibold", color="#263442")
            ax.set_axisbelow(True)
            ax.grid(color="#EBEFF3", linewidth=.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set(color="#CBD2D9", linewidth=.7)
            ax.tick_params(length=0, labelsize=8, colors="#697582")
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(nbins=5))
                axis.label.set(color="#52606D", fontsize=8.5)
    handles = [Line2D([], [], color=color, lw=2.5, label=label)
               for color, label in zip(COLORS, FIDELITIES)]
    handles.extend([
        Line2D([], [], marker="o", ls="none", color="#697582", markerfacecolor="white", label="Start"),
        Line2D([], [], marker="D", ls="none", color="#697582", markersize=5, label="End"),
        Line2D([], [], ls=":", color="#AFB8C2", label="Paired step"),
    ])
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8)
    return fig


def action_figure(pairs, records, probabilities, distances, index, actions):
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    record = records[index]
    fig = plt.figure(figsize=(7.9, 3.7), layout="constrained")
    images, *charts = fig.subfigures(1, 3, width_ratios=(.8, 1, 1))
    fig.suptitle(f"Paired frame {record['step']} · Goal: {record['metadata']['object_goal']}", fontsize=12)
    for ax, domain, label in zip(images.subplots(2, 1), ("source", "target"), FIDELITIES):
        with Image.open(pairs / record[domain]) as image:
            ax.imshow(image)
        ax.set_title(label, loc="left", fontsize=9, pad=3)
        ax.set_axis_off()
    x = np.arange(len(actions))
    for chart, title, views, tv in zip(charts, ("Direct", "Aligned"), probabilities, distances):
        chart.suptitle(f"{title} · TV {tv[index]:.2f}", fontsize=10, fontweight="semibold")
        axes = chart.subplots(2, 1, sharex=True, sharey=True)
        for ax, label, values, color, alpha in zip(axes, FIDELITIES, views, COLORS, (.20, .40)):
            ax.bar(x, values[index], width=.68, color=color, alpha=alpha)
            ax.set(xticks=x, xticklabels=[a.capitalize() for a in actions], ylim=(0, 1), yticks=(0, .5, 1))
            ax.set_title(label, loc="left", fontsize=9, pad=3)
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].tick_params(axis="x", length=0)
        chart.supylabel("Probability", fontsize=9)
    return fig
