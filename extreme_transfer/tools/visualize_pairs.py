"""Render paired source/target observations side by side."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import tyro
from tqdm import tqdm


@dataclass
class Config:
    pairs_dir: Path = Path("data/pointnav/pairs")
    output: Path = Path("data/pointnav/pairs/preview.mp4")
    frames: int = 2_000
    fps: int = 30


def write_video(config: Config) -> int:
    manifest = config.pairs_dir / "manifest.jsonl"
    records = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: config.frames]
    if not records:
        raise ValueError(f"No pairs in {manifest}")

    first = [
        cv2.imread(str(config.pairs_dir / records[0][domain]))
        for domain in ("source", "target")
    ]
    if any(image is None for image in first):
        raise ValueError("Could not read the first observation pair")
    height = max(image.shape[0] for image in first)
    width = max(image.shape[1] for image in first)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(config.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        config.fps,
        (2 * width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {config.output}")

    written = 0
    try:
        for record in tqdm(records, desc="Writing preview"):
            images = [
                cv2.imread(str(config.pairs_dir / record[domain]))
                for domain in ("source", "target")
            ]
            if any(image is None for image in images):
                raise ValueError(f"Could not read pair at step {record['step']}")
            images = [cv2.resize(image, (width, height)) for image in images]
            writer.write(cv2.hconcat(images))
            written += 1
    finally:
        writer.release()
    return written


def main(config: Config):
    print(f"Wrote {write_video(config)} frames to {config.output}")


if __name__ == "__main__":
    main(tyro.cli(Config))
