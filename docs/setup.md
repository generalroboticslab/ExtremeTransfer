# Environment setup

Run commands from the repository root. We currently support Linux only.

```bash
conda env create -f environment.yml
conda activate extreme
```

# Download datasets

## Source Environment Houses

Download the procedurally generated ProcTHOR-100K-Hard (~957MB). Both ObjectNav and PointNav policy training uses this as the source environment for policy training.

```bash
mkdir -p data/objectnav
hf download GeneralRoboticsLab/ExtremeTransfer-ProcTHOR-100K-Hard procthor-100k.zip --repo-type dataset --local-dir "data/downloads"
mv "data/downloads/procthor-100k.zip" data/objectnav/ && unzip -nq data/objectnav/procthor-100k.zip -d data/objectnav/
```

For experiments with AllenAI’s original 10k houses, see [Download the original ProcTHOR-10K houses](../extreme_transfer/tasks/objectnav/README.md#download-the-original-procthor-10k-houses).

## Habitat scenes and episodes

Download ObjectNav v1, ObjectNav v2, and PointNav v1 episodes, with HM3D v0.2 validation scenes. This requires [Matterport access](https://matterport.com/partners/meta).

```bash
export HABITAT_USERNAME=your_matterport_token_id
export HABITAT_PASSWORD=your_matterport_token_secret
DATA_DIR="$PWD/data" bash scripts/habitat/download_datasets.sh
```

The resulting organization should be:

```text
data/
  objectnav/hm3d/v1/
  objectnav/hm3d/v2/
  pointnav/hm3d/v1/
  scene_datasets/
```

## Paired observations

Each pair contains a Habitat RGB image and a corresponding symbolic view rendered at the same pose. Choose `5k` (<1GB) for a small alignment experiment or `160k` (default, ~12GB per task) for the full 2K–160K sweep. 

```bash
bash scripts/download_pairs.sh ObjectNav 160k
# For small scale experiment
bash scripts/download_pairs.sh ObjectNav 5k 
# For Pointnav
bash scripts/download_pairs.sh PointNav 160k 
```
You can also [generate your own source environment houses](../extreme_transfer/tasks/objectnav/README.md#generate-the-training-houses) and [collect custom paired data for alignment](experiments.md#collecting-paired-data).


# Download pretrained encoders

Obtain [access](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) to the DINOv3 weights and set `HF_TOKEN` for authenticated downloads. The default encoder we use is DINOv3-B (~340MB).

```bash
export HF_TOKEN=hf_xxx
hf download facebook/dinov3-vitb16-pretrain-lvd1689m --local-dir checkpoints/pretrained/dinov3-base
```

We also support the following encoders mentioned in our paper for ablation studies.

```bash
hf download facebook/dinov3-vits16-pretrain-lvd1689m --local-dir checkpoints/pretrained/dinov3-small
hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir checkpoints/pretrained/dinov3-large
hf download google/siglip2-base-patch16-224 --local-dir checkpoints/pretrained/siglip2-base
hf download microsoft/resnet-101 --local-dir checkpoints/pretrained/resnet-101
```
