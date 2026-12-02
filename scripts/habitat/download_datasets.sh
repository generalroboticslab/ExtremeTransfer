#!/usr/bin/env bash
set -euo pipefail

: "${HABITAT_USERNAME:?Set HABITAT_USERNAME}"
: "${HABITAT_PASSWORD:?Set HABITAT_PASSWORD}"
: "${DATA_DIR:?Set DATA_DIR to the Habitat data directory}"

python -m habitat_sim.utils.datasets_download \
  --no-replace --username "$HABITAT_USERNAME" --password "$HABITAT_PASSWORD" \
  --uids hm3d_val_v0.2 --data-path "$DATA_DIR"

scenes="$DATA_DIR/versioned_data/hm3d-0.2/hm3d"
alias_path="$DATA_DIR/scene_datasets/hm3d_v0.2"
if [[ ! -f "$scenes/hm3d_annotated_basis.scene_dataset_config.json" ]]; then
  echo "Missing HM3DSem v0.2 scene configuration in $scenes" >&2
  exit 1
elif [[ ! "$DATA_DIR/scene_datasets/hm3d" -ef "$scenes" ]]; then
  echo "PointNav expects $DATA_DIR/scene_datasets/hm3d to point to $scenes" >&2
  exit 1
elif [[ ! -e "$alias_path" && ! -L "$alias_path" ]]; then
  ln -srT "$scenes" "$alias_path"
elif [[ ! "$alias_path" -ef "$scenes" ]]; then
  echo "Existing $alias_path points somewhere other than $scenes" >&2
  exit 1
fi

for DATASET in pointnav/hm3d/v1 objectnav/hm3d/v2 objectnav/hm3d/v1; do
  TASK=${DATASET%%/*}
  VERSION=${DATASET##*/}
  DESTINATION="$DATA_DIR/datasets/$DATASET"
  ARCHIVE="${TASK}_hm3d_${VERSION}.zip"
  mkdir -p "$DESTINATION"
  wget --continue \
    --directory-prefix "$DESTINATION" \
    "https://dl.fbaipublicfiles.com/habitat/data/datasets/$DATASET/$ARCHIVE"
  unzip -o "$DESTINATION/$ARCHIVE" -d "$DESTINATION"

  # Releases can wrap the train/val directories in an archive-specific folder.
  TRAIN_HEADER=$(find -H "$DESTINATION" -type f -path '*/train/train.json.gz')
  EPISODE_ROOT=${TRAIN_HEADER%/train/train.json.gz}
  if [[ ! -f "$TRAIN_HEADER" || ! -f "$EPISODE_ROOT/val/val.json.gz" ]]; then
    echo "Expected one train/val episode dataset under $DESTINATION" >&2
    exit 1
  fi

  CONFIG_PATH="$DATA_DIR/$DATASET"
  if [[ ! -e "$CONFIG_PATH" && ! -L "$CONFIG_PATH" ]]; then
    mkdir -p "$(dirname "$CONFIG_PATH")"
    ln -srT "$EPISODE_ROOT" "$CONFIG_PATH"
  elif [[ ! -f "$CONFIG_PATH/train/train.json.gz" || ! -f "$CONFIG_PATH/val/val.json.gz" ]]; then
    echo "Incomplete episode dataset at $CONFIG_PATH. Downloaded episodes are in $EPISODE_ROOT." >&2
    exit 1
  elif [[ ! "$CONFIG_PATH" -ef "$EPISODE_ROOT" ]]; then
    echo "Keeping existing $CONFIG_PATH. Downloaded episodes are in $EPISODE_ROOT." >&2
  fi
done
