#!/usr/bin/env bash
set -euo pipefail

TASK=${1:?Usage: collect_target.sh pointnav|objectnav CHECKPOINT BACKBONE [FRAMES] [OUTPUT_DIR] [--workers N] [--gpus 0,1,...] [HYDRA_ARGS...]}
CHECKPOINT=${2:?Provide a checkpoint path}
BACKBONE=${3:?Provide the checkpoint backbone}
shift 3
OVERRIDES=()
if [[ $# -gt 0 && $1 != -* && $1 != *=* ]]; then
  OVERRIDES+=("habitat_baselines.eval.collect_frames=$1")
  shift
fi
if [[ $# -gt 0 && $1 != -* && $1 != *=* ]]; then
  OVERRIDES+=("habitat_baselines.eval.collect_frames_dir=$1")
  shift
fi
HYDRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --workers|--workers=*)
      if [[ $1 == *=* ]]; then VALUE=${1#*=}; else shift; VALUE=${1:-}; fi
      [[ $VALUE =~ ^[1-9][0-9]*$ ]] || { echo '--workers requires a positive integer' >&2; exit 2; }
      OVERRIDES+=("habitat_baselines.eval.collect_workers=$VALUE") ;;
    --gpus|--gpus=*)
      if [[ $1 == *=* ]]; then VALUE=${1#*=}; else shift; VALUE=${1:-}; fi
      [[ $VALUE =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo '--gpus requires comma-separated GPU indices' >&2; exit 2; }
      OVERRIDES+=("habitat_baselines.eval.collect_gpus=[$VALUE]") ;;
    *) HYDRA_ARGS+=("$1") ;;
  esac
  shift
done
case "$TASK" in
  pointnav|objectnav) ;;
  *) echo "Unknown task: $TASK" >&2; exit 2 ;;
esac

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO_ROOT"
# Keep Hydra's inspection commands visible without starting a collection log.
INSPECT=false
for ARG in "${HYDRA_ARGS[@]}"; do
  case "$ARG" in
    --cfg|--cfg=*|-c|--help|-h|--info|--info=*|-i) INSPECT=true ;;
  esac
done
if ! "$INSPECT"; then
  if [[ -z ${COLLECT_LOG_FILE:-} ]]; then
    mkdir -p logs
    COLLECT_LOG_FILE=$(mktemp "logs/collect-${TASK}-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
  fi
  mkdir -p "$(dirname "$COLLECT_LOG_FILE")"
  # Save the terminal stream before redirecting Python and simulator output.
  exec 3>&2 >>"$COLLECT_LOG_FILE" 2>&1
  export COLLECT_LOG_FILE COLLECT_PROGRESS_FD=3
  trap 'STATUS=$?; printf "\nCollection failed (exit %s). See %s\n" "$STATUS" "$COLLECT_LOG_FILE" >&3; exit "$STATUS"' ERR
fi
WANDB_MODE=disabled python -u -m extreme_transfer.integrations.run \
  --config-path="$REPO_ROOT/configs" \
  --config-name="$TASK/collect" \
  habitat_baselines.rl.ddppo.backbone="$BACKBONE" \
  habitat_baselines.eval_ckpt_path_dir="$CHECKPOINT" \
  "${OVERRIDES[@]}" \
  "${HYDRA_ARGS[@]}"
