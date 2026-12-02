#!/usr/bin/env bash
set -euo pipefail

TASK=${1:?Usage: train.sh pointnav|objectnav [VER_ARGS...] (NPROC_PER_NODE defaults to 8)}
shift
case "$TASK" in
  pointnav|objectnav) ;;
  *) echo "Unknown task: $TASK (expected pointnav or objectnav)" >&2; exit 2 ;;
esac
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO_ROOT"

exec torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-8}" \
  -m extreme_transfer.integrations.train --task "$TASK" "$@"
