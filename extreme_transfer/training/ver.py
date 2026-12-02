"""Shared VER training for source and Habitat navigation environments."""
import os
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from omegaconf import OmegaConf

from habitat.config.default import patch_config
from habitat.config.default_structured_configs import (
    AgentConfig,
    DatasetConfig,
    HabitatConfig,
    TaskConfig,
)
from habitat_baselines.config.default_structured_configs import HabitatBaselinesRLConfig
from habitat_baselines.rl.ddppo.ddp_utils import find_free_port, get_distrib_size
from habitat_baselines.rl.ppo.single_agent_access_mgr import linear_lr_schedule
from habitat_baselines.rl.ver.ver_trainer import VERTrainer

import extreme_transfer.integrations.source_env  # noqa: F401 - register source adapters
from extreme_transfer.models.policy import MyPointNavResNetPolicy


@dataclass
class VERConfig:
    seed: int = 0
    env_seed: int = 0
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = True
    wandb_project_name: str = "extremetransfer"
    wandb_entity: Optional[str] = None
    capture_video: bool = True
    window_size: int = 3
    checkpoint_freq: int = 300
    max_episode_steps: int = 500

    total_timesteps: int = 400_000_000
    learning_rate: float = 2.5e-4
    num_envs: int = 16
    num_steps: int = 128
    anneal_lr: bool = False
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 2
    update_epochs: int = 3
    norm_adv: bool = False
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.2

    backbone: str = "dino_base"
    cca_model_path: Path = Path("checkpoints/cca_models/pointnav_5k_48dim.pkl")
    pred_model_path: Optional[Path] = None
    distrib_backend: str = "nccl"
    num_inference_workers: int = 2
    variable_experience: bool = True
    overlap_rollouts_and_learn: bool = False
    run_name: Optional[str] = None


def build_config(config: VERConfig, task: str, env_class=None, env_kwargs=None, *, habitat_config=None):
    """Translate the existing CLI options into native Habitat configuration."""
    if config.pred_model_path and config.backbone != "dino_pred":
        raise ValueError("--pred-model-path requires --backbone dino_pred")
    if config.backbone == "dino_pred" and (config.pred_model_path is None or not config.pred_model_path.is_file()):
        raise ValueError("--pred-model-path must name an existing predictive checkpoint for dino_pred")
    if config.num_envs < config.num_minibatches or config.num_envs % config.num_minibatches:
        raise ValueError("num_envs must be divisible by num_minibatches on every rank")
    local_rank, _, world_size = get_distrib_size()
    if world_size > 1 and config.distrib_backend.lower() == "nccl" and not torch.cuda.is_available():
        raise RuntimeError("the NCCL backend requires CUDA; use --distrib-backend gloo")

    if world_size > 1 and not config.run_name and not ("MASTER_ADDR" in os.environ or os.environ.get("SLURM_JOB_ID")):
        raise ValueError("set --run-name when launching distributed VER without torchrun/SLURM")
    tags = f"{task}_{config.backbone}"
    if config.backbone == "dino_cca":
        tags += f"_{config.cca_model_path.stem}"
    elif config.backbone == "dino_pred" and config.pred_model_path:
        tags += f"_{config.pred_model_path.stem}"
    domain = "source" if habitat_config is None else "habitat"
    run_name = config.run_name or f"{datetime.now():%m%d_%H%M}_ver_{domain}_{tags}"

    if habitat_config is None:
        habitat = HabitatConfig(
            seed=config.seed,
            env_task="ExtremeTransferSourceEnv",
            task=TaskConfig(),
            dataset=DatasetConfig(
                type="ExtremeTransferSource-v0",
                content_scenes=["source"],
                metadata={
                    "env": {"_target_": f"{env_class.__module__}.{env_class.__qualname__}",
                            **(env_kwargs or {})},
                    "seed": config.seed,
                    "env_seed": config.env_seed,
                    "capture_video": config.capture_video,
                    "max_episode_steps": config.max_episode_steps,
                    "run_name": run_name,
                },
            ),
        )
        habitat.simulator.agents = {"main_agent": AgentConfig()}
        habitat = OmegaConf.structured(habitat)
    else:
        habitat = OmegaConf.create(OmegaConf.to_container(habitat_config.habitat, resolve=True))
        habitat.seed = config.seed
        habitat.dataset.split = "train"
        habitat.environment.max_episode_steps = config.max_episode_steps
        habitat.simulator.habitat_sim_v0.gpu_device_id = local_rank
    baselines = HabitatBaselinesRLConfig(
        trainer_name="ver",
        torch_gpu_id=local_rank,
        num_environments=config.num_envs,
        num_updates=-1,
        total_num_steps=config.total_timesteps,
        num_checkpoints=-1,
        checkpoint_interval=config.checkpoint_freq,
        checkpoint_folder=f"checkpoints/{run_name}",
        tensorboard_dir=f"runs/{run_name}",
        video_dir=f"videos/{run_name}",
        writer_type="wb" if config.track else "tb",
        verbose=False,
        force_torch_single_threaded=True,
        load_resume_state_config=False,
    )
    baselines.wb.project_name = config.wandb_project_name
    baselines.wb.entity = config.wandb_entity or ""
    baselines.wb.run_name = run_name
    ppo = baselines.rl.ppo
    ppo.clip_param = config.clip_coef
    ppo.ppo_epoch = config.update_epochs
    ppo.num_mini_batch = config.num_minibatches
    ppo.value_loss_coef = config.vf_coef
    ppo.entropy_coef = config.ent_coef
    ppo.lr = config.learning_rate
    ppo.max_grad_norm = config.max_grad_norm
    ppo.num_steps = config.num_steps
    ppo.use_linear_lr_decay = config.anneal_lr
    ppo.gamma = config.gamma
    ppo.tau = config.gae_lambda
    ppo.reward_window_size = config.window_size
    ppo.use_normalized_advantage = config.norm_adv
    ppo.use_clipped_value_loss = config.clip_vloss
    # Habitat's VER reads policy and distributed settings from rl.ddppo.
    ddppo = baselines.rl.ddppo
    ddppo.backbone = config.backbone
    ddppo.rnn_type = "LSTM"
    ddppo.num_recurrent_layers = 2
    ddppo.distrib_backend = config.distrib_backend
    # dino_base's projection lives in visual_fc; cache only its frozen pooled tokens.
    ddppo.train_encoder = config.backbone not in ("dino_base", "dino_cca", "dino_pred")
    baselines.rl.ver.num_inference_workers = config.num_inference_workers
    baselines.rl.ver.variable_experience = config.variable_experience
    baselines.rl.ver.overlap_rollouts_and_learn = config.overlap_rollouts_and_learn
    native = OmegaConf.create({
        "habitat": habitat,
        "habitat_baselines": OmegaConf.structured(baselines),
        "source" if habitat_config is None else "training": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(config).items()},
    })
    policy = native.habitat_baselines.rl.policy.main_agent
    OmegaConf.set_struct(policy, False)
    policy.name = MyPointNavResNetPolicy.__name__
    policy.high_fid = habitat_config is not None
    policy.cca_model_path = str(config.cca_model_path.resolve())
    if habitat_config is not None:
        policy.obs_transforms = habitat_config.habitat_baselines.rl.policy.main_agent.obs_transforms
    policy.pred_model_path = str(config.pred_model_path.resolve()) if config.pred_model_path else None
    return patch_config(native)


class SourceVERTrainer(VERTrainer):
    def _create_agent(self, resume_state, **kwargs):
        kwargs["lr_schedule_fn"] = linear_lr_schedule
        return super()._create_agent(resume_state, **kwargs)

    def _update_agent(self):
        learning_rate = self._agent.updater.optimizer.param_groups[0]["lr"]
        losses = super()._update_agent()
        losses["learning_rate"] = learning_rate
        return losses

    def save_checkpoint(self, file_name, extra_state=None):
        # Keep checkpoints weights-only-loadable and let target eval choose its config.
        checkpoint = {
            **self._agent.get_save_state(),
            "config": None,
            "source_config" if "source" in self.config else "training_config":
                OmegaConf.to_container(self.config, resolve=True),
            "extra_state": extra_state,
        }
        folder = Path(self.config.habitat_baselines.checkpoint_folder)
        torch.save(checkpoint, folder / file_name)
        torch.save(checkpoint, folder / "latest.pth")


def train(config: VERConfig, task: str, env_class=None, env_kwargs=None, *, habitat_config=None):
    native = build_config(config, task, env_class, env_kwargs, habitat_config=habitat_config)
    launch_store = None
    _, rank, world_size = get_distrib_size()
    if world_size > 1 and "MASTER_ADDR" in os.environ:
        os.environ.setdefault("MAIN_ADDR", os.environ["MASTER_ADDR"])
        # Share automatic names even when Habitat's port was supplied explicitly.
        if "MAIN_PORT" not in os.environ or not config.run_name:
            launch_store, rank, _ = next(torch.distributed.rendezvous("env://"))
        if "MAIN_PORT" not in os.environ:
            # Reuse torchrun's rendezvous to share a separate port for Habitat.
            key = f"extreme_transfer_ver_port_{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}"
            if rank == 0:
                launch_store.set(key, str(find_free_port()))
            os.environ["MAIN_PORT"] = launch_store.get(key).decode()
    elif world_size > 1 and not config.run_name:
        Path("runs").mkdir(parents=True, exist_ok=True)
        launch_store = torch.distributed.FileStore(
            str(Path("runs") / f".ver-launch-{int(os.environ['SLURM_JOB_ID'])}"), world_size)
    if launch_store is not None and not config.run_name:
        key = f"extreme_transfer_ver_run_name_{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}"
        if rank == 0:
            launch_store.set(key, native.habitat_baselines.wb.run_name)
        run_name = launch_store.get(key).decode()
        native = build_config(replace(config, run_name=run_name), task, env_class, env_kwargs,
                              habitat_config=habitat_config)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = config.torch_deterministic
    print(f"VER run: {native.habitat_baselines.wb.run_name}", flush=True)
    trainer = SourceVERTrainer(native)
    try:
        trainer.train()
    finally:
        # Also clean up workers if initialization or learning raises.
        workers = list(getattr(trainer, "environment_workers", []))
        workers += list(getattr(trainer, "inference_workers", []))
        for name in ("report_worker", "preemption_decider"):
            worker = getattr(trainer, name, None)
            if worker is not None:
                workers.append(worker)
        for worker in workers:
            worker.close()
        for worker in workers:
            worker.join()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
