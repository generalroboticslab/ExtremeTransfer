"""Measure a policy's cross-fidelity action agreement on held-out ObjectNav pairs."""

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy.special import rel_entr
import torch
import tyro

from .demo_helpers import action_probabilities, goal_ids, load_policy
from extreme_transfer.alignment.utils import split_scenes


def main(pairs_dir: Path, checkpoint: Path, cca_model_path: Optional[Path] = None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    with (pairs_dir / "manifest.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    _, holdout, _ = split_scenes(pairs_dir, len(rows))
    if not len(holdout):
        raise ValueError("Action agreement requires held-out pairs")
    records = [rows[i] for i in holdout]
    goals = goal_ids(records)

    probabilities = {}
    with torch.inference_mode():
        for view in ("source", "target"):
            policy = load_policy(checkpoint, cca_model_path, high_fid=(view == "target"))
            actions = []
            for row, goal in zip(records, goals):
                with Image.open(pairs_dir / row[view]) as image:
                    rgb = torch.from_numpy(np.array(image.convert("RGB"))).unsqueeze(0).cuda()
                visual = policy.net.visual_encoder({"rgb": rgb})
                actions.append(action_probabilities(policy, visual, [goal])[0])
            probabilities[view] = np.asarray(actions, dtype=np.float64)

    source, target = probabilities["source"], probabilities["target"]
    matches = (source.argmax(axis=1) == target.argmax(axis=1)).sum()
    mean_kl = rel_entr(source, target).sum(axis=1).mean()
    print(f"{matches}/{len(records)} matching actions ({matches / len(records):.1%}), KL={mean_kl:.3f} nats")


if __name__ == "__main__":
    tyro.cli(main)
