#!/usr/bin/env bash
set -euo pipefail

TASK=${1:?Usage: evaluate.sh pointnav|objectnav CHECKPOINT BACKBONE [ALIGNMENT_MODEL] [--hm3d-version v1|v2 (ObjectNav episodes)] [HYDRA_ARGS...]}
CHECKPOINT=${2:?Provide a policy checkpoint path}
BACKBONE=${3:?Provide the checkpoint backbone}
shift 3
case "$TASK" in
  pointnav|objectnav) ;;
  *) echo "Unknown task: $TASK (expected pointnav or objectnav)" >&2; exit 2 ;;
esac
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
RUN_NAME=$(basename "$(dirname "$CHECKPOINT")")
VIDEO_DIR="$REPO_ROOT/videos/hm3d/$RUN_NAME"
CONFIG_NAME="$TASK/target"
NUM_ENVIRONMENTS=32
cd "$REPO_ROOT"

EXTRA_ARGS=()
if [[ "$BACKBONE" == dino_cca ]]; then
  CCA_MODEL=${1:?Pass a CCA checkpoint when BACKBONE is dino_cca}
  shift
  EXTRA_ARGS+=(+habitat_baselines.rl.policy.main_agent.cca_model_path="$CCA_MODEL")
  EXTRA_ARGS+=(+habitat_baselines.rl.policy.main_agent.high_fid=true)
fi
if [[ "$BACKBONE" == dino_pred ]]; then
  PRED_MODEL=${1:?Pass a predictive checkpoint when BACKBONE is dino_pred}
  shift
  EXTRA_ARGS+=(+habitat_baselines.rl.policy.main_agent.pred_model_path="$PRED_MODEL")
  EXTRA_ARGS+=(+habitat_baselines.rl.policy.main_agent.high_fid=true)
fi

if [[ "${1:-}" == --hm3d-version ]]; then
  if [[ "$TASK" != objectnav ]]; then
    echo "--hm3d-version is only supported for objectnav" >&2
    exit 2
  fi
  case "${2:-}" in
    v1)
      CONFIG_NAME=objectnav/target_hm3d_v1
      NUM_ENVIRONMENTS=20
      VIDEO_DIR="$REPO_ROOT/videos/hm3d-v1/$RUN_NAME"
      ;;
    v2) ;;
    *) echo "--hm3d-version requires v1 or v2" >&2; exit 2 ;;
  esac
  shift 2
fi

SEED_RESULTS=()
for SEED in 0 1 2; do
  VIDEO_OPTIONS='[]'
  SEED_RESULTS+=("$(python -u -m extreme_transfer.integrations.run \
    --config-path="$REPO_ROOT/configs" \
    --config-name="$CONFIG_NAME" \
    habitat_baselines.evaluate=true \
    habitat_baselines.num_environments="$NUM_ENVIRONMENTS" \
    habitat_baselines.eval.split=val \
    habitat_baselines.test_episode_count=-1 \
    habitat_baselines.writer_type=tb \
    habitat_baselines.eval_ckpt_path_dir="$CHECKPOINT" \
    habitat_baselines.rl.ddppo.backbone="$BACKBONE" \
    "habitat_baselines.eval.video_option=$VIDEO_OPTIONS" \
    "habitat_baselines.video_dir=$VIDEO_DIR" \
    habitat.seed="$SEED" \
    "${EXTRA_ARGS[@]}" \
    "$@" \
    2>&1 | tee >(cat >&2) | sed -n 's/.*Average episode //p')")
done

printf '%s\0' "${SEED_RESULTS[@]}" | python -c '
import math
import sys
from statistics import mean, pstdev

results = {}
for seed, output in enumerate(sys.stdin.read().split("\0")[:-1]):
    rows = [line.rsplit(": ", 1) for line in output.splitlines()]
    results[seed] = {name: float(value) for name, value in rows}
    if len(results[seed]) != len(rows):
        sys.exit(f"Cannot summarize multiple evaluations for seed {seed}")
if not results or not results[0] or any(r.keys() != results[0].keys() for r in results.values()):
    sys.exit("Cannot summarize: missing metrics or inconsistent metrics across seeds")
if any(not math.isfinite(v) for r in results.values() for v in r.values()):
    sys.exit("Cannot summarize: non-finite metric value")

print(f"\nResults across {len(results)} seeds (mean ± std, ddof=0):")
for name in sorted(results[0]):
    values = [r[name] for r in results.values()]
    print(f"{name}: {mean(values):.4f} ± {pstdev(values):.4f}")
'
