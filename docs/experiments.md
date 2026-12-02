# Experiment options

Run commands from repo root. Default commands run CCA alignment method with 160K pairs of observations using DINOv3-B.

## Encode Features

We provide 160K paired low-high fidelity observation datasets for both ObjectNav and PointNav through huggingface download links (see [setup](setup.md#paired-observations)). You may also collect custom paired data following [instructions](#collecting-paired-data).

Given paired observations, encode them once and save features to disk.

```bash
python -m extreme_transfer.alignment.encode --pairs-dir data/objectnav/release-160k/pairs \
  --model-name dinov3-base --gpus 0,1,2,3,4,5,6,7
```

| Argument | Default | Description |
| --- | --- | --- |
| `--pairs-dir` | `data/pointnav/pairs` | Directory containing paired images. Use `data/objectnav/release-5k/pairs` for smaller scale experiment. |
| `--model-name` | `dinov3-base` | Supports `dinov3-small`, `dinov3-large`, `siglip2-base`, and `resnet-101`. Use the same name when fitting alignment. |
| `--batch-size` | `64` | Pairs per batch per device. Reduce this if GPU memory is limited. |
| `--device` | `cuda` | Use `cuda:0` for a specific GPU or `cpu` for CPU encoding. |
| `--gpus` | Unset | Select multiple GPUs for encoding, e.g. `0,1,2,3`.|

## Alignment

Fit an alignment method on the saved features.

```bash
python -m extreme_transfer.alignment cca --pairs-dir data/objectnav/release-160k/pairs --output-dir results/cca_analysis/objectnav-160k --train-sizes 160000 --no-shuffle
```

| Argument | Description |
| --- | --- |
| `METHOD` | Subcommand after `extreme_transfer.alignment`. Choose `cca`, `ridge_reg` (ridge regression), `procrustes` (orthogonal Procrustes), or `relative_rep` (relative representations). |
| `--pairs-dir` | Directory containing the encoded pairs. For the small release, use `data/objectnav/release-5k/pairs`. |
| `--output-dir` | Directory for fit results. Its final name also identifies the projector directory under `checkpoints/<method>_model/`. |
| `--train-sizes` | Pass one or more of `2000 5000 10000 20000 40000 80000 160000`. Use `5000` with the small release. |
| `--no-shuffle` | Preserve the released subset order (already shuffled). For freshly collected pairs, use `--shuffle`. |
| `--components` | CCA dimensions to compare, e.g. `32 64 128 256`. We default to saving the best `128` component projectors. |
| `--regularizations` | Pass one or more strengths for CCA or ridge. The saved fit uses the best held-out top-5 retrieval score. |
| `--model-name` | Match the encoder used for feature extraction. |
| `--encode-mode` | Choose `flatten` (default), `pool`, or `cls`. ResNet-101 uses `pool`. |

## Train a policy in source environment

```bash
torchrun --standalone --nproc-per-node=8 -m extreme_transfer.tasks.objectnav.train \
  --backbone dino_cca --cca-model-path checkpoints/cca_model/objectnav-160k/cca_160.0k.pkl \
  --run-name objectnav_dino_cca_160k
```

| Argument | Description |
| --- | --- |
| `--backbone` | Use `dino_cca` for CCA or `dino_pred` for the other alignment methods. Direct-transfer baselines use `dino_base` (frozen DINOv3-B) or `resnet18` (end-to-end training). |
| `--cca-model-path` | CCA projector file for `dino_cca`. The projector records the encoder selected during alignment. |
| `--pred-model-path` | Ridge, Procrustes, or relative-representation projector for `dino_pred`. The projector should be fit it with `--model-name dinov3-base --encode-mode flatten`.|
| `--run-name` | Give each policy its own name. Checkpoints go in `checkpoints/<run-name>/`. |
| `--ablation` | ObjectNav only. `full` is the default. `random-context` randomizes non-goal symbols during training and uses the full-context projector. For `no-context`, rebuild the pairs with `--exclude-non-goal` and refit alignment. |
| `--house-dir` | ObjectNav only. Defaults to ProcTHOR-100K-Hard. Pass `None` for the [original ProcTHOR-10K houses](../extreme_transfer/tasks/objectnav/README.md#download-the-original-procthor-10k-houses). |
| `--total-timesteps` | Use `400000000` for ObjectNav (default) or `100000000` for PointNav. |

## Evaluating a policy in Habitat

Run the command to evaluate and report  mean and standard deviation SR \& SPL across three seeds.

```bash
bash scripts/habitat/evaluate.sh objectnav checkpoints/objectnav_dino_cca_160k/latest.pth \
  dino_cca checkpoints/cca_model/objectnav-160k/cca_160.0k.pkl --hm3d-version v2
```

| Argument | Description |
| --- | --- |
| `TASK` | First positional argument. Use `objectnav` or `pointnav` (2,500 v1 validation episodes). |
| `CHECKPOINT` | Second positional argument. Path to the trained policy’s `.pth` file. |
| `BACKBONE` | Third positional argument. Use the policy’s training backbone (`dino_cca`, `dino_pred`, `dino_base`, or `resnet18`). |
| `ALIGNMENT_MODEL` | Fourth positional argument for `dino_cca` and `dino_pred`. Pass the same projector file used for training. Omit for direct transfer. |
| `--hm3d-version` | ObjectNav only. Choose `v1` (2,000 validation episodes) or `v2` (default, 1,000). |
| `habitat_baselines.test_episode_count` | Episodes per seed. Append `habitat_baselines.test_episode_count=100` for a short evaluation. The default uses the full validation split. |

## Optional experiments

### Collecting Paired Data

Our released paired datasets are collected by rolling out an unaligned policy trained in the abstract environments directly in HM3D training scenes. To collect custom paired data, download the HM3D v0.2 training scenes first:

```bash
python -m habitat_sim.utils.datasets_download --uids hm3d_train_v0.2 --data-path "$PWD/data" --username "$HABITAT_USERNAME" --password "$HABITAT_PASSWORD" --no-replace
```

Deploy a custom data collection policy. For instance, a policy trained the abstract environment with a frozen DINOv3-B encoder:

```bash
bash scripts/habitat/collect_target.sh objectnav checkpoints/objectnav_dino_base/latest.pth dino_base 200000 data/objectnav/custom/raw3d --workers 8 --gpus 0,1,2,3,4,5,6,7
```

The above collects target environment observations and records states. Run the command below to construct abstract, symbolic correspondences.

```bash
python -m extreme_transfer.tasks.objectnav.pairs --data-dir data/objectnav/custom --workers 8
```

### Direct Habitat training

Train a policy directly in Habitat simulator. After downloading the training scenes, run `bash scripts/habitat/train.sh objectnav --backbone dino_base --run-name objectnav_habitat`.
