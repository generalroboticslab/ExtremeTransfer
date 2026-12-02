#!/usr/bin/env bash
set -euo pipefail

task=${1-}
size=${2-160k}
if [[ $# -gt 2 || ( $task != ObjectNav && $task != PointNav ) || ( $size != 5k && $size != 160k ) ]]; then
  echo "Usage: bash scripts/download_pairs.sh {ObjectNav|PointNav} [5k|160k]" >&2
  exit 2
fi

dest="data/${task,,}/release-$size"
archive="${task,,}-pairs-$size"
files=("$archive.zip")
if [[ $size == 160k ]]; then
  files+=("$archive-validation.zip")
fi

hf download "GeneralRoboticsLab/ExtremeTransfer-${task}-Pairs-160K" \
  "${files[@]}" --repo-type dataset --local-dir "$dest"
for file in "${files[@]}"; do
  unzip -oq "$dest/$file" -d "$dest"
done
