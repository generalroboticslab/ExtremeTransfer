"""ProcTHOR's scripts/example.py, with the final overrides and a resumable GPU loop."""

import copy
import fcntl
import gzip
import hashlib
import importlib.metadata
import inspect
import json
import math
import random
import signal
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import cv2
import torch.multiprocessing as mp
import tyro
import yaml
from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering
from procthor import databases, generation
from procthor.constants import PROCTHOR_INITIALIZATION
from procthor.generation import HouseGenerator, PROCTHOR10K_ROOM_SPEC_SAMPLER, doors, objects, small_objects
from procthor.generation.room_specs import RoomSpecSampler
from procthor.utils.types import SamplingVars
from tqdm import tqdm

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs/objectnav/generate_procthor.yaml"
SIM_COMMIT = "af96708ae41e697a7335c38ecfb44e80ed66adf0"  # Matches ProcTHOR 0.0.1's schema.
NATIVE_ANCHOR = objects.ProceduralRoom.sample_anchor_location
NATIVE_SAMPLE = objects.sample_and_add_floor_asset
NATIVE_PLACE = objects.ProceduralRoom.sample_place_asset_in_rectangle
NATIVE_GROUPS = databases._get_asset_groups
NATIVE_SMALL = small_objects.default_add_small_objects
NATIVE_CONSTANTS = {module: {key: copy.deepcopy(value) for key, value in vars(module).items()
                            if key.isupper() and isinstance(value, (int, float, dict, list))}
                    for module in (objects, doors)}
NATIVE_PRIORITIES = copy.deepcopy(databases.DEFAULT_PROCTHOR_DATABASE.PRIORITY_ASSET_TYPES)
NATIVE_ANNOTATIONS = databases.DEFAULT_PROCTHOR_DATABASE.PLACEMENT_ANNOTATIONS.copy()


def number(value, low=0, high=math.inf):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Expected a finite number in [{low}, {high}], got {value!r}")


def load_config(path):
    with Path(path).open() as stream:
        config = yaml.safe_load(stream)
    required = {
        "run": "num_houses output_dir gpus workers_per_gpu split seed max_attempts house_timeout spawn_pose_retries",
        "layout": "interior_boundary_scale max_floor_objects room_count_weights lowfi_min_connected_fraction",
        "modules": "objects doors",
        "furniture": "p_choose_corner priority_asset_types placement_annotations yaw_jitter_degrees",
        "clutter": "max_decorative_copies_per_receptacle",
    }
    if not isinstance(config, dict) or config.keys() != required.keys():
        raise ValueError(f"Config sections must be {list(required)}")
    for section, keys in required.items():
        if not isinstance(config[section], dict) or config[section].keys() != set(keys.split()):
            raise ValueError(f"{section} requires exactly: {keys}")
    run, layout = config["run"], config["layout"]
    for key in ("num_houses", "max_attempts", "house_timeout", "workers_per_gpu"):
        if type(run[key]) is not int or run[key] < 1:
            raise ValueError(f"run.{key} must be a positive integer")
    if type(run["spawn_pose_retries"]) is not int or run["spawn_pose_retries"] < 0:
        raise ValueError("run.spawn_pose_retries must be a nonnegative integer")
    cap = config["clutter"]["max_decorative_copies_per_receptacle"]
    if type(cap) is not int or not 1 <= cap <= small_objects.MAX_OF_TYPE_ON_RECEPTACLE:
        raise ValueError("Decorative copies must be an integer from 1 to the stock limit (3)")
    if type(run["seed"]) is not int or not 0 <= run["seed"] < 2**32 - run["num_houses"] + 1:
        raise ValueError("House seeds must fit NumPy's unsigned 32-bit range")
    if run["split"] not in {"train", "val", "test"} or not isinstance(run["output_dir"], str) or not run["output_dir"].strip():
        raise ValueError("Require a train/val/test split and a nonempty output_dir")
    gpus = run["gpus"]
    if not isinstance(gpus, list) or not gpus or len(set(gpus)) != len(gpus) or any(type(gpu) is not int or gpu < 0 for gpu in gpus):
        raise ValueError("run.gpus must list distinct nonnegative GPU indices")
    low, high = layout["interior_boundary_scale"]
    number(low, 0.001)
    number(high, low)
    budget = layout["max_floor_objects"]
    if budget.keys() != {"population", "weights"} or not budget["population"] or len(budget["population"]) != len(budget["weights"]):
        raise ValueError("max_floor_objects requires equally sized population/weights lists")
    if any(type(n) is not int or n < 1 for n in budget["population"]):
        raise ValueError("Floor-object budgets must be positive integers")
    for weight in budget["weights"]:
        number(weight, 0.001)
    number(layout["lowfi_min_connected_fraction"], 0, 1)
    return config


def configure(config):
    """Change only the final settings; all other behavior comes from the pinned package."""
    if importlib.metadata.version("procthor") != "0.0.1.dev0":
        raise ValueError("Install the ProcTHOR 0.0.1 commit pinned in environment.yml")
    # Start each configuration from the package defaults, including after a tuned config.
    for module, settings in NATIVE_CONSTANTS.items():
        for key, value in settings.items():
            setattr(module, key, copy.deepcopy(value))
    objects.ProceduralRoom.sample_anchor_location = NATIVE_ANCHOR
    objects.sample_and_add_floor_asset = NATIVE_SAMPLE
    objects.ProceduralRoom.sample_place_asset_in_rectangle = NATIVE_PLACE
    generation.default_add_small_objects = NATIVE_SMALL
    database = databases.DEFAULT_PROCTHOR_DATABASE
    database.PRIORITY_ASSET_TYPES = copy.deepcopy(NATIVE_PRIORITIES)
    database.PLACEMENT_ANNOTATIONS = NATIVE_ANNOTATIONS.copy()
    database.ASSET_GROUPS = NATIVE_GROUPS()
    databases._get_asset_groups = NATIVE_GROUPS
    databases.get_spawnable_asset_group_info.cache_clear()
    for name, settings in config["modules"].items():
        module = {"objects": objects, "doors": doors}[name]
        for key, value in settings.items():
            original = getattr(module, key)  # Reject unknown upstream constants before starting Unity.
            if isinstance(original, dict):
                if not value.keys() <= original.keys():
                    raise ValueError(f"Unknown {name}.{key} fields")
                for amount in value.values():
                    number(amount)
                original.update(value)
            elif isinstance(original, (int, float)):
                number(value, 0, 1 if key.startswith("P_") else math.inf)
                setattr(module, key, value)
            elif key == "OPEN_ROOM_CONNECTIONS":
                connections = copy.deepcopy(value)
                for connection in connections:
                    connection["between"] = set(connection["between"])
                    if len(connection["between"]) != 2 or not connection["between"] <= {"Kitchen", "LivingRoom", "Bedroom", "Bathroom"}:
                        raise ValueError("Open connections require two known room types")
                    number(connection["p"], 0, 1)
                    number(connection["pFrame"], 0, 1)
                setattr(module, key, connections)
            else:
                raise ValueError(f"Unsupported override: {name}.{key}")

    furniture = config["furniture"]
    number(furniture["p_choose_corner"], 0, 1)
    for kind, angle in furniture["yaw_jitter_degrees"].items():
        if kind not in database.ASSET_DATABASE:
            raise ValueError(f"Unknown yaw-jitter type: {kind}")
        number(angle, 0, 180)
    for room, kinds in furniture["priority_asset_types"].items():
        if room not in database.PRIORITY_ASSET_TYPES or not set(kinds) <= database.ASSET_DATABASE.keys():
            raise ValueError(f"Invalid priority types for {room}")
    database.PRIORITY_ASSET_TYPES.update(copy.deepcopy(furniture["priority_asset_types"]))
    for kind, fields in furniture["placement_annotations"].items():
        if kind not in database.PLACEMENT_ANNOTATIONS.index or not fields.keys() <= set(database.PLACEMENT_ANNOTATIONS.columns):
            raise ValueError(f"Unknown placement type/field: {kind}")
        for key, value in fields.items():
            if key.endswith("s") and key.startswith("in"):
                if type(value) is not int or not 0 <= value <= 255:
                    raise ValueError(f"{kind}.{key} requires a room weight in [0,255]")
            elif type(value) is not bool:
                raise ValueError(f"{kind}.{key} requires a boolean")
            database.PLACEMENT_ANNOTATIONS.loc[kind, key] = value
    database.FLOOR_ASSET_DICT.clear()

    if (config["layout"]["room_count_weights"] is None
            and furniture["p_choose_corner"] == 1
            and not any(furniture[key] for key in ("priority_asset_types", "placement_annotations", "yaw_jitter_degrees"))
            and config["clutter"]["max_decorative_copies_per_receptacle"] == small_objects.MAX_OF_TYPE_ON_RECEPTACLE):
        # Leave native placement and group rotations untouched, including their RNG calls.
        return PROCTHOR10K_ROOM_SPEC_SAMPLER

    from extreme_transfer.tasks.objectnav.env import GOAL_TYPES, SOURCE_GOAL_ALIASES, ObjectNav2D
    height = inspect.signature(ObjectNav2D).parameters["obstacle_height"].default
    decorative_types = set()
    for kind, models in database.ASSET_DATABASE.items():
        eligible = [model for model in models if model["split"] in (config["run"]["split"], None)]
        if SOURCE_GOAL_ALIASES.get(kind, kind) not in GOAL_TYPES and eligible and all(
            max(model["boundingBox"]["y"], model.get("states", {}).get("open", {}).get("boundingBox", {}).get("y", 0)) <= height
            for model in eligible
        ):
            decorative_types.add(kind)
    # 0.0.1 only has a global cap; replace its repetition loop until upstream offers a per-type limit.
    source = inspect.getsource(NATIVE_SMALL)
    loop = "for _ in range(num_of_type):"
    if source.count(loop) != 1:
        raise RuntimeError("ProcTHOR's small-object loop changed; review the per-type cap")
    scope = dict(vars(small_objects), decorative_types=decorative_types,
                 decorative_cap=config["clutter"]["max_decorative_copies_per_receptacle"])
    exec(source.replace(loop, "for _ in range(min(num_of_type, decorative_cap) if group['childObjectType'] in decorative_types else num_of_type):"), scope)
    generation.default_add_small_objects = scope[NATIVE_SMALL.__name__]

    groups = database.ASSET_GROUPS
    for group in groups.values():
        for member in group["assetMetadata"].values():
            member["randomness"]["dtheta"] = max(
                (furniture["yaw_jitter_degrees"][kind] for kind in member["assetIds"] if kind in furniture["yaw_jitter_degrees"]),
                default=member["randomness"]["dtheta"],
            )
    database.ASSET_GROUPS = groups
    databases._get_asset_groups = lambda: database.ASSET_GROUPS  # Native loader rereads group files.
    databases.get_spawnable_asset_group_info.cache_clear()

    def sample_anchor(room, rectangle):
        anchor = NATIVE_ANCHOR(room, rectangle)
        return (None, None, 4, "inMiddle") if anchor[-1] == "inCorner" and random.random() >= furniture["p_choose_corner"] else anchor

    def sample_asset(**kwargs):
        asset = NATIVE_SAMPLE(**kwargs)
        if asset is None:
            return None
        candidate, anchor = asset.copy(), kwargs["anchor_type"]
        if not objects.is_chosen_asset_group(asset) and anchor == "inMiddle":
            kind = database.ASSET_ID_DATABASE[asset["assetId"]]["objectType"]
            if furniture["yaw_jitter_degrees"].get(kind, 0):
                angle = random.uniform(-furniture["yaw_jitter_degrees"][kind], furniture["yaw_jitter_degrees"][kind])
                c, s = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
                candidate.update(xSize=asset["xSize"] * c + asset["zSize"] * s,
                                 zSize=asset["xSize"] * s + asset["zSize"] * c, yaw_jitter=angle)
        if anchor == "inMiddle":
            x_margin = z_margin = 2 * objects.MARGIN["middle"]
        else:
            margin = objects.MARGIN["corner" if anchor == "inCorner" else "edge"]
            x_margin = 2 * margin["sides"] + (objects.PADDING_AGAINST_WALL if anchor == "inCorner" else 0)
            z_margin = margin["front"] + margin["back"] + objects.PADDING_AGAINST_WALL
        width, depth = candidate["xSize"] + x_margin, candidate["zSize"] + z_margin
        if candidate["rotated"]:
            width, depth = depth, width
        x0, z0, x1, z1 = kwargs["rectangle"]
        if width < x1 - x0 and depth < z1 - z0:
            return candidate
        # Preserve cardinal yaw when standalone jitter won't fit; reject oversized sampled groups.
        return None if objects.is_chosen_asset_group(asset) else asset

    def place_asset(room, **kwargs):
        NATIVE_PLACE(room, **kwargs)
        angle = kwargs["asset"].get("yaw_jitter", 0)
        if angle:
            room.assets[-1].rotation = (room.assets[-1].rotation + angle) % 360

    objects.ProceduralRoom.sample_anchor_location = sample_anchor
    objects.sample_and_add_floor_asset = sample_asset
    objects.ProceduralRoom.sample_place_asset_in_rectangle = place_asset
    specs = copy.deepcopy(PROCTHOR10K_ROOM_SPEC_SAMPLER.room_specs)
    totals = defaultdict(float)
    for spec in specs:
        totals[len(spec.room_type_map)] += spec.sampling_weight
    weights = config["layout"]["room_count_weights"]
    if weights is None:
        return PROCTHOR10K_ROOM_SPEC_SAMPLER
    if not weights or not weights.keys() <= totals.keys():
        raise ValueError(f"Room counts must be selected from {sorted(totals)}")
    for weight in weights.values():
        number(weight, 0.001)
    specs = [spec for spec in specs if len(spec.room_type_map) in weights]
    for spec in specs:
        spec.sampling_weight *= weights[len(spec.room_type_map)] / totals[len(spec.room_type_map)]
    return RoomSpecSampler(specs)


def connected_fraction(house):
    from extreme_transfer.tasks.objectnav import env as source
    with patch.object(source, "_load_houses", return_value=[house]), source.ObjectNav2D() as env:
        env._load_house(house, list(source._objects_in(house["objects"])))
        mask = env.traversable_mask
        _, _, components, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        return float(components[1:, cv2.CC_STAT_AREA].max() / mask.sum()) if mask.any() else 0.


def fingerprint(config):
    settings = {key: value for key, value in config.items() if key != "run"}
    settings["run"] = {key: config["run"][key] for key in ("seed", "split", "spawn_pose_retries")}
    settings["simulator_commit"] = SIM_COMMIT
    return hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate(house, controller, retries):
    """Retry only a bad starting pose, retaining the furnished house and all native checks."""
    for attempt in range(retries + 1):
        warnings = house.validate(controller)
        if set(warnings) != {"TeleportFull"} or attempt == retries:
            return warnings
        house.data["metadata"]["agent"] = house.choose_agent_pose()


def stop_simulator(controller):
    if controller.server is None:
        return
    process = controller.server.unity_proc
    try:
        controller.stop()
    finally:
        # Native stop can kill without waiting, particularly after an interrupted start.
        if process is not None:
            if process.poll() is None:
                process.kill()
            # ponytail: wait out slow GPU teardown; a permanently hung driver needs an external watchdog.
            process.wait()


def worker(rank, config):
    cv2.setNumThreads(1)  # Houses run in parallel; avoid a machine-sized OpenCV pool per worker.
    run, layout = config["run"], config["layout"]
    sampler, controller, generator = configure(config), None, None
    output, digest = Path(run["output_dir"]), fingerprint(config)
    def timed_out(*_):
        raise TimeoutError(f"House {index} {phase} exceeded {timeout}s")
    signal.signal(signal.SIGALRM, timed_out)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        # ponytail: fixed strides can leave a slow tail; use a task queue if throughput needs it.
        workers = min(run["num_houses"], len(run["gpus"]) * run["workers_per_gpu"])
        gpu = run["gpus"][rank % len(run["gpus"])]
        indices = range(rank, run["num_houses"], workers)
        for index in tqdm(indices, desc=f"GPU {gpu} worker {rank}", position=rank):
            filename = output / f"{index:06d}.json.gz"
            settings = {"seed": run["seed"] + index, "split": run["split"], "config_sha256": digest}
            if filename.exists():
                with gzip.open(filename, "rt") as stream:
                    metadata = json.load(stream)["metadata"]
                if metadata.get("generation") != settings or metadata.get("warnings") != {}:
                    raise ValueError(f"Cannot resume incompatible/unvalidated house: {filename}")
                continue
            failure, template, restart, seeded = None, None, False, False
            for attempt in range(run["max_attempts"]):
                try:
                    # ponytail: SIGALRM cannot interrupt a stuck native call; add a watchdog if that becomes an issue.
                    phase, timeout = ("startup", 300) if controller is None or restart else ("generation", run["house_timeout"])
                    signal.alarm(timeout)
                    if controller is None:
                        # Retain the controller before launching Unity so failed starts can be cleaned up.
                        controller = Controller(download_only=True, gpu_device=gpu, platform=CloudRendering,
                                                quality="Low", commit_id=SIM_COMMIT,
                                                **{key: value for key, value in PROCTHOR_INITIALIZATION.items() if key != "branch"})
                        controller.initialization_parameters = {
                            key: value for key, value in PROCTHOR_INITIALIZATION.items() if key not in {"branch", "scene"}}
                        restart = True
                    if restart:
                        # Reuse AI2-THOR's own crash-recovery sequence; keep this house's template.
                        signal.alarm(0)
                        stop_simulator(controller)
                        controller.server = None
                        signal.alarm(timeout)
                        controller.start(width=controller.width, height=controller.height, x_display=controller.x_display)
                        event = controller.reset(PROCTHOR_INITIALIZATION["scene"])
                        if event.metadata["actionReturn"]:
                            controller.server.set_init_params(event.metadata["actionReturn"])
                        controller.step(action="SetRandomSeed", seed=settings["seed"], renderImage=False)
                        restart = False
                        phase, timeout = "generation", run["house_timeout"]
                        signal.alarm(timeout)
                    if generator is None:
                        generator = HouseGenerator(split=run["split"], controller=controller, seed=run["seed"], room_spec_sampler=sampler)
                    if not seeded:
                        generator.set_seed(settings["seed"])
                        seeded = True
                    if template is None and layout["room_count_weights"] is not None:
                        # Tag 0.0.1 ignores generator.room_spec; retain one template across retries.
                        template = sampler.sample()
                        generator.room_spec_sampler = RoomSpecSampler([template])
                    house, _ = generator.sample(sampling_vars=SamplingVars(
                        interior_boundary_scale=random.uniform(*layout["interior_boundary_scale"]),
                        max_floor_objects=random.choices(**layout["max_floor_objects"])[0]))
                    warnings = validate(house, controller, run["spawn_pose_retries"])
                    if warnings or (layout["lowfi_min_connected_fraction"]
                                    and connected_fraction(house.data) < layout["lowfi_min_connected_fraction"]):
                        raise ValueError(f"Native validation or low-fi connectivity failed: {warnings}")
                    break
                except (TimeoutError, ConnectionError) as error:
                    failure, restart = error, controller is not None
                    print(f"House {index}, attempt {attempt + 1}: restarting simulator after {error}", file=sys.stderr, flush=True)
                except Exception as error:
                    failure = error
                    server = controller.server if controller is not None else None
                    process = server.unity_proc if server is not None else None
                    restart |= controller is not None and (
                        server is None or process is not None and process.poll() is not None
                        or server.client_pipe is not None and server.client_pipe.closed)
                finally:
                    signal.alarm(0)
            else:
                raise RuntimeError(f"House {index} failed after {run['max_attempts']} attempts") from failure
            signal.alarm(0)
            house.data["metadata"]["generation"] = settings
            temporary = filename.with_name(filename.name + ".tmp.json.gz")
            house.to_json(str(temporary), compressed=True)
            temporary.replace(filename)
    finally:
        signal.alarm(0)
        if controller is not None:
            stop_simulator(controller)


def main(config: Path = DEFAULT_CONFIG):
    settings = load_config(config)
    configure(settings)  # Reject invalid package overrides before writing output or starting workers.
    output = Path(settings["run"]["output_dir"])
    snapshot, digest = output / "generation-config.json", fingerprint(settings)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".generation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another generator is already writing {output}") from error
        if snapshot.exists() and json.loads(snapshot.read_text())["config_sha256"] != digest:
            raise ValueError("Generation settings changed; choose a fresh output_dir")
        temporary = snapshot.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"config_sha256": digest, "config": settings}, indent=2, allow_nan=False) + "\n")
        temporary.replace(snapshot)
        run = settings["run"]
        mp.spawn(worker, args=(settings,), nprocs=min(run["num_houses"], len(run["gpus"]) * run["workers_per_gpu"]), join=True)


if __name__ == "__main__":
    tyro.cli(main)
