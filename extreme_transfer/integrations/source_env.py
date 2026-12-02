"""Adapt source Gym environments to Habitat dataset and environment factories."""

from pathlib import Path

import gym
from hydra.utils import instantiate

from habitat.core.dataset import Dataset
from habitat.core.registry import registry

from extreme_transfer.tasks.wrappers import EpisodeRecordVideo


def _wrap_env(env, index: int, config, run_name: str):
    env = gym.wrappers.TimeLimit(env, max_episode_steps=config.max_episode_steps)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    if config.capture_video and index == 0:
        env = EpisodeRecordVideo(env, str(Path("videos") / run_name))
    return env


@registry.register_dataset(name="ExtremeTransferSource-v0")
class SourceDataset(Dataset):
    """Placeholder for Habitat factories; source Gym envs sample their own episodes."""

    def __init__(self, config=None):
        self.episodes = []


@registry.register_env(name="ExtremeTransferSourceEnv")
class SourceEnv(gym.Wrapper):
    def __init__(self, config, dataset=None):
        settings = config.dataset.metadata
        index = config.seed - settings.seed
        super().__init__(
            _wrap_env(instantiate(settings.env), index, settings, settings.run_name)
        )
        self._seed_offset = settings.env_seed - settings.seed
        self._reset_seed = None

    def seed(self, seed=None):
        self._reset_seed = None if seed is None else seed + self._seed_offset
        return [self._reset_seed]

    def reset(self, **kwargs):
        if self._reset_seed is not None:
            kwargs.setdefault("seed", self._reset_seed)
            self._reset_seed = None
        return self.env.reset(**kwargs)

    def step(self, action):
        observation, reward, done, info = self.env.step(action)
        if done:
            info["spl"] = float(info["spl_ratio"]) if info["success"] else 0.0
        return observation, reward, done, info
