"""Collect low-fi oracle RGB/action pairs: python -m extreme_transfer.tasks.objectnav.oracle_demonstrations."""

import fcntl
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import cv2
import tyro

from extreme_transfer.tasks.objectnav.env import ACTIONS, DEFAULT_HOUSE_DIR, GOAL_TYPES, ObjectNav2D


@dataclass
class Config:
    output_dir: Path = Path("data/objectnav/oracle_demonstrations")
    total_steps: int = 2_000_000
    workers: int = 32
    max_episode_steps: int = 500
    seed: int = 0
    house_dir: Path = DEFAULT_HOUSE_DIR
    resume: bool = False


def _collect_worker(config, worker, workers, budget, episode_offset=0):
    cv2.setNumThreads(1)
    env = ObjectNav2D(house_dir=config.house_dir)
    steps = episodes = successes = timeouts = 0
    budget_truncated_episode = None
    started = time.monotonic()
    try:
        while steps < budget:
            episode = episode_offset + worker + episodes * workers
            observation = env.reset(seed=config.seed + episode)
            goal = env.goal_type
            directory = config.output_dir / f".{episode:08d}"
            directory.mkdir()
            done = False
            for frame in range(min(config.max_episode_steps, budget - steps)):
                action = env.optimal_action()
                path = directory / f"{frame:06d}_action-{ACTIONS[action]}_goal-{goal}.png"
                # OpenCV writes BGR; the environment supplies RGB.
                if not cv2.imwrite(str(path), cv2.cvtColor(observation["rgb"], cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"Could not save {path}")
                observation, _, done, info = env.step(action)
                steps += 1
                if steps % 10_000 == 0:
                    print(f"worker {worker}: {steps:,}/{budget:,} frames, "
                          f"{steps / (time.monotonic() - started):.1f} frames/s", flush=True)
                if done:
                    successes += int(info["success"])
                    break
            if not done:
                if frame + 1 == config.max_episode_steps:
                    timeouts += 1
                else:
                    budget_truncated_episode = episode
            # Publish the folder only after all its frames have been written.
            directory.rename(config.output_dir / f"{episode:08d}")
            episodes += 1
    finally:
        env.close()
    return dict(worker=worker, start_episode=episode_offset + worker,
                steps=steps, episodes=episodes, successes=successes,
                timeouts=timeouts, budget_truncated_episode=budget_truncated_episode)


def collect(config: Config):
    if min(config.total_steps, config.workers, config.max_episode_steps) < 1 or config.seed < 0:
        raise ValueError("steps, workers and episode limit must be positive; seed must be nonnegative")
    if not any(config.house_dir.glob("[0-9]*.json.gz")):
        raise FileNotFoundError(f"No house files in {config.house_dir}")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    # A stable lock file also protects atomic replacements of collection.json.
    lock_path = config.output_dir / ".collection.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary_path = config.output_dir / "collection.json"
        previous = None
        episode_offset = existing_steps = existing_episodes = 0
        if config.resume:
            previous = json.loads(summary_path.read_text())
            if previous["status"] != "complete":
                raise ValueError("Only completed collections can be extended")
            for name in ("seed", "max_episode_steps", "house_dir"):
                old, new = previous["config"][name], getattr(config, name)
                if name == "house_dir":
                    old, new = Path(old).resolve(), Path(new).resolve()
                if old != new:
                    raise ValueError(f"Cannot change {name} when extending a collection")
            directories = [path for path in config.output_dir.iterdir() if path.is_dir()]
            if any(not path.name.isdecimal() for path in directories):
                raise ValueError("Collection contains incomplete or unexpected episode folders")
            existing_steps = sum(sum(entry.name.endswith(".png") for entry in os.scandir(path))
                                 for path in directories)
            existing_episodes = len(directories)
            if (existing_steps, existing_episodes) != (previous["steps"], previous["episodes"]):
                raise ValueError("Existing files do not match the completed collection summary")
            episode_offset = max((int(path.name) for path in directories), default=-1) + 1
            if config.total_steps < existing_steps:
                raise ValueError("Total steps cannot be less than the existing frame count")
            if config.total_steps == existing_steps:
                return previous
        elif any(path != lock_path for path in config.output_dir.iterdir()):
            raise FileExistsError(f"Use an empty output directory or --resume: {config.output_dir}")
        remaining = config.total_steps - existing_steps
        workers = min(config.workers, remaining)
        summary = dict(config=asdict(config), actions=ACTIONS, goals=GOAL_TYPES,
                       status="collecting", workers=workers,
                       steps=existing_steps, episodes=existing_episodes,
                       previous_collection=previous)
        temporary = summary_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary, default=str, indent=2) + "\n")
        temporary.replace(summary_path)
        # Limit numerical thread pools before spawned workers import the environment.
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[variable] = "1"
        started = time.monotonic()
        results = []
        print(f"Collecting {remaining:,} additional frames with {workers} workers into {config.output_dir}; "
              f"target {config.total_steps:,}, first episode {episode_offset}", flush=True)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            # Fixed quotas truncate at most one final episode per worker;
            # use complete-episode quotas if an exact frame count is no longer required.
            futures = [pool.submit(_collect_worker, config, worker, workers,
                                   remaining // workers + (worker < remaining % workers), episode_offset)
                       for worker in range(workers)]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"worker {result['worker']} finished: {result['steps']:,} frames, "
                      f"{result['episodes']:,} episodes", flush=True)
        count = existing_steps + sum(result["steps"] for result in results)
        assert count == config.total_steps, (count, config.total_steps)
        elapsed = time.monotonic() - started
        summary.update(status="complete", steps=count,
                       episodes=existing_episodes + sum(result["episodes"] for result in results),
                       seconds=elapsed + (previous["seconds"] if previous else 0),
                       worker_results=sorted(results, key=lambda result: result["worker"]))
        temporary.write_text(json.dumps(summary, default=str, indent=2) + "\n")
        temporary.replace(summary_path)
        print(f"Saved {count:,} total frames in {summary['episodes']:,} episodes "
              f"({elapsed:.1f}s this run)", flush=True)
        return summary


if __name__ == "__main__":
    collect(tyro.cli(Config))
