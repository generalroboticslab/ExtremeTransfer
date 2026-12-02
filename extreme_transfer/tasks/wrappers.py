"""Gym wrappers shared by navigation tasks."""

from pathlib import Path

import gym


class EpisodeRecordVideo(gym.wrappers.RecordVideo):
    # Fixes premature recording bug in gym 0.23 & renames saved video to include episode info
    def reset(self, **kwargs):
        self._resetting = True
        obs = super().reset(**kwargs)
        self._resetting = False
        return obs

    def _video_enabled(self):
        return getattr(self, "_resetting", False) and super()._video_enabled()

    def step(self, action):
        was_recording = self.recording
        observation, reward, done, info = super().step(action)
        if done and was_recording:
            recorder = self.video_recorder
            path = Path(recorder.path)
            if path.exists():
                suffix = _episode_video_suffix(info)
                new_path = path.with_name(f"{path.stem}-{suffix}{path.suffix}")
                path.rename(new_path)
                metadata_path = Path(recorder.metadata_path)
                new_metadata_path = new_path.with_suffix(".meta.json")
                if metadata_path.exists():
                    metadata_path.rename(new_metadata_path)
                recorder.path = str(new_path)
                recorder.metadata_path = str(new_metadata_path)
        return observation, reward, done, info


def _episode_video_suffix(info):
    target = info["target"]
    target = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(target))
    success = bool(info["success"])
    spl = float(info["spl_ratio"]) if success else 0.0
    return f"target={target}-success={str(success).lower()}-spl={spl:.3f}"
