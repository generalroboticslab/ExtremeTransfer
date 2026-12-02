"""Launch disjoint scene collectors into one dataset, with one progress bar."""

from contextlib import suppress
import os
from pathlib import Path
import signal

from omegaconf import OmegaConf
from tqdm import tqdm
import torch.multiprocessing as mp


def worker_configs(config, scenes, gpus):
    evaluation = config.habitat_baselines.eval
    if evaluation.collect_workers < 1 or evaluation.collect_frames < 1:
        raise ValueError("Parallel collection requires positive workers and frames")
    scenes = sorted(set(scenes))
    if not scenes:
        raise ValueError("No scenes available for collection")
    if not gpus or any(gpu < 0 for gpu in gpus):
        raise ValueError("GPU indices must be nonnegative")
    count = min(evaluation.collect_workers, len(scenes), evaluation.collect_frames)
    quota, remainder = divmod(evaluation.collect_frames, count)
    configs = []
    for index in range(count):
        worker = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        baselines = worker.habitat_baselines
        baselines.eval.collect_workers = 1
        baselines.eval.collect_gpus = []
        baselines.eval.collect_frames = quota + (index < remainder)
        baselines.num_environments = 1
        baselines.load_resume_state_config = False
        baselines.torch_gpu_id = gpus[index % len(gpus)]
        worker.habitat.simulator.habitat_sim_v0.gpu_device_id = baselines.torch_gpu_id
        worker.habitat.dataset.split = baselines.eval.split
        worker.habitat.dataset.content_scenes = scenes[index::count]
        worker.habitat.seed += index
        configs.append(worker)
    return configs


def collect_worker(index, configs, progress):
    os.setsid()  # Keep each simulator and its collector in one process group.
    from extreme_transfer.integrations.run import execute_exp
    from extreme_transfer.integrations.collector import HabitatCollector

    HabitatCollector.file_prefix = f"{index:04d}_"
    HabitatCollector.progress_counter = progress
    execute_exp(configs[index], "eval")


def run_workers(configs):
    output = Path(configs[0].habitat_baselines.eval.collect_frames_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Collection requires an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    work_dir = output / ".workers"
    work_dir.mkdir()  # Also reserves the output against concurrent launchers.
    for index, config in enumerate(configs):
        worker_dir = work_dir / f"worker-{index:04d}"
        worker_dir.mkdir()
        baselines = config.habitat_baselines
        baselines.eval.collect_frames_dir = str(output)
        baselines.tensorboard_dir = str(worker_dir / "tb")
        baselines.checkpoint_folder = str(worker_dir / "checkpoints")
        baselines.video_dir = str(worker_dir / "videos")
        baselines.log_file = str(worker_dir / "habitat.log")
        OmegaConf.save(config, worker_dir.with_suffix(".yaml"))

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    total = sum(config.habitat_baselines.eval.collect_frames for config in configs)
    progress = mp.get_context("spawn").Value("q", 0)
    terminal_fd = int(os.environ.get("COLLECT_PROGRESS_FD", "2"))
    with os.fdopen(terminal_fd, "w", closefd=False) as terminal, \
            tqdm(total=total, desc="Collecting", unit="frame", file=terminal,
                 dynamic_ncols=True,
                 postfix={"log": os.environ.get("COLLECT_LOG_FILE", "stderr")}) as bar:
        workers = mp.spawn(collect_worker, args=(configs, progress), nprocs=len(configs), join=False)
        previous_sigterm = signal.signal(signal.SIGTERM, interrupt)
        try:
            while not workers.join(timeout=0.2):
                # A dead worker must not leave the display waiting on its lock.
                if progress.get_lock().acquire(False):
                    try:
                        bar.update(progress.value - bar.n)
                    finally:
                        progress.get_lock().release()
            bar.update(progress.value - bar.n)
        finally:
            # PyTorch supervises worker failures; also clean up simulator descendants.
            for process in workers.processes:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                if process.is_alive():
                    process.kill()
                process.join()
            signal.signal(signal.SIGTERM, previous_sigterm)


def collect_parallel(config):
    from habitat import make_dataset, read_write
    import torch

    baselines = config.habitat_baselines
    if not baselines.evaluate:
        raise ValueError("Worker arguments are only supported for collection")
    if baselines.eval.should_load_ckpt and not Path(baselines.eval_ckpt_path_dir).is_file():
        raise ValueError("Parallel collection requires a checkpoint file")
    gpus = list(baselines.eval.collect_gpus) or [baselines.torch_gpu_id]
    available = torch.cuda.device_count()
    if any(gpu < 0 or gpu >= available for gpu in gpus):
        raise ValueError(f"Requested GPUs {gpus}, but only {available} CUDA devices are visible")
    dataset_config = config.habitat.dataset.copy()
    with read_write(dataset_config):
        dataset_config.split = baselines.eval.split
    dataset = make_dataset(dataset_config.type)
    scenes = list(dataset_config.content_scenes)
    if "*" in scenes:
        scenes = dataset.get_scenes_to_load(dataset_config)
    # A sharded dataset header containing episodes would bypass scene filtering.
    # Refuse that layout rather than silently collecting those episodes in every worker.
    with read_write(dataset_config):
        dataset_config.content_scenes = []
    if make_dataset(dataset_config.type, config=dataset_config).episodes:
        raise ValueError("Dataset header contains shared episodes; scene sharding would overlap")
    run_workers(worker_configs(config, scenes, gpus))
