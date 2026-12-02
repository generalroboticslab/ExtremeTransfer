"""Encode paired observations into vision feature shards."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.multiprocessing as mp
import tyro
from PIL import Image
from tqdm import tqdm
from transformers import AutoConfig, AutoImageProcessor, AutoModel

from extreme_transfer.alignment.utils import empty_output_dirs, rlbench_target_views


@dataclass
class Config:
    pairs_dir: Path = Path("data/pointnav/pairs")
    model_name: str = "dinov3-base"  # Name under checkpoints/pretrained, or a model path/Hub ID.
    batch_size: int = 64
    device: str = "cuda"
    gpus: str = ""


def _encode(images, processor, model, device: torch.device) -> dict[str, torch.Tensor]:
    inputs = processor(images=images, return_tensors="pt").to(device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
        outputs = model(**inputs)
        tokens = outputs.last_hidden_state
        if tokens.ndim == 4:  # ResNet: use its global average pooling.
            return {"pool": outputs.pooler_output.flatten(1).float().cpu()}
        return {
            "pool": tokens.mean(dim=1).float().cpu(),
            # DINO CLS or SigLIP attention pooling.
            "cls": outputs.pooler_output.flatten(1).float().cpu().clone(),
            "flatten": tokens.flatten(start_dim=1).float().cpu(),
        }


def image_views(record):
    views = {"source": record["source"], "target": record["target"]}
    for name, path in sorted(record.get("targets", {}).items()):
        if not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name:
            raise ValueError(f"Invalid target view name: {name!r}")
        if path != record["target"]:
            views["target_" + name] = path
    return views


def _encode_worker(index, config, records, devices, progress):
    device = torch.device(devices[index])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if len(devices) > 1:
        torch.set_num_threads(max(1, torch.get_num_threads() // len(devices)))
    output_dir = config.pairs_dir / f"feature_{Path(config.model_name).name}"
    model_path = Path("checkpoints/pretrained") / config.model_name
    if not model_path.is_dir():
        model_path = config.model_name
    processor = AutoImageProcessor.from_pretrained(
        model_path, token=os.getenv("HF_TOKEN"), use_fast=True
    )
    model_config = AutoConfig.from_pretrained(model_path, token=os.getenv("HF_TOKEN"))
    model = (
        AutoModel.from_pretrained(
            model_path, config=getattr(model_config, "vision_config", model_config),
            token=os.getenv("HF_TOKEN"),
        )
        .to(device)
        .eval()
    )
    starts = range(index * config.batch_size, len(records), len(devices) * config.batch_size)
    if progress is None:
        starts = tqdm(starts, desc="Encoding pairs")
    for start in starts:
        batch_views = [image_views(record) for record in records[start : start + config.batch_size]]
        shard = f"{start // config.batch_size:06d}.pt"
        for domain in batch_views[0]:
            images = []
            for paths in batch_views:
                with Image.open(config.pairs_dir / paths[domain]) as image:
                    images.append(image.convert("RGB"))
            for mode, features in _encode(images, processor, model, device).items():
                path = output_dir / mode / domain / shard
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(features, path)
        if progress is not None:
            progress[index] += len(batch_views)


def encode_pairs(config: Config) -> int:
    output_dir = config.pairs_dir / f"feature_{Path(config.model_name).name}"
    with empty_output_dirs(output_dir):
        return _encode_pairs(config)


def _encode_pairs(config: Config) -> int:
    if config.batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = torch.device(config.device)
    devices = [str(device)]
    if config.gpus:
        if device.type != "cuda":
            raise ValueError("--gpus requires a CUDA --device")
        try:
            gpus = [int(value) for value in config.gpus.split(",")]
        except ValueError as error:
            raise ValueError("--gpus must be comma-separated integers, e.g. 0,1,2,3") from error
        if len(set(gpus)) != len(gpus) or any(gpu < 0 for gpu in gpus):
            raise ValueError("--gpus must contain distinct nonnegative indices")
        devices = [f"cuda:{gpu}" for gpu in gpus]
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; pass --device cpu")
        if any((torch.device(value).index or 0) >= torch.cuda.device_count() for value in devices):
            raise ValueError(f"Requested {devices}, but only {torch.cuda.device_count()} CUDA devices are visible")

    manifest = config.pairs_dir / "manifest.jsonl"
    records = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"No pairs in {manifest}")
    view_names = list(image_views(records[0]))
    required_views = rlbench_target_views(config.pairs_dir)
    for record in records:
        views = image_views(record)
        if list(views) != view_names:
            raise ValueError("All paired records must provide the same source and target views")
        if len(required_views) > 1 and (set(record.get("targets", {})) != set(required_views)
                                       or record["targets"]["front"] != record["target"]
                                       or any("target_" + view not in views for view in required_views[1:])):
            raise ValueError(f"RLBench records must provide {required_views}, with front as the primary target")
        for path in views.values():
            if not (config.pairs_dir / path).is_file():
                raise FileNotFoundError(config.pairs_dir / path)
    devices = devices[:(len(records) + config.batch_size - 1) // config.batch_size]

    if len(devices) == 1:
        _encode_worker(0, config, records, devices, None)
    else:
        # Each worker owns one slot. These counters only drive the progress display.
        progress = mp.get_context("spawn").Array("q", len(devices), lock=False)
        workers = mp.spawn(_encode_worker, args=(config, records, devices, progress),
                           nprocs=len(devices), join=False)
        try:
            with tqdm(total=len(records), desc="Encoding pairs", unit="pair") as bar:
                while not workers.join(timeout=0.2):
                    bar.update(sum(progress) - bar.n)
                bar.update(sum(progress) - bar.n)
        finally:
            for process in workers.processes:
                if process.is_alive():
                    process.terminate()
                process.join()
    return len(records)


def main(config: Config):
    count = encode_pairs(config)
    print(f"Encoded {count} pairs under {config.pairs_dir}/feature_{Path(config.model_name).name}")


if __name__ == "__main__":
    main(tyro.cli(Config))
