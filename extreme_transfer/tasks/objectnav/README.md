# ProcTHOR source houses

ObjectNav and PointNav both load ProcTHOR-100K-Hard from `data/objectnav/procthor-100k/train/` by default. [Download and extract the released houses](../../../docs/setup.md#source-environment-houses).

## Generate the training houses

To regenerate the houses, run the command below from the repository root in the `(extreme)` conda environment. The generator uses ProcTHOR to sample and validate 100,000 houses. You can modify generation configuration [here](../../../configs/objectnav/generate_procthor.yaml).

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m extreme_transfer.tasks.objectnav.generate_procthor_dataset
```

## Preview generated houses

Run the following command to save house previews to `data/objectnav/procthor-100k/preview`.

```bash
python -m extreme_transfer.tasks.objectnav.preview_houses
```

## Download the original ProcTHOR-10K houses

To download the AI2 official ProcTHOR-10K, run this in the `extreme` environment.

```bash
python -c 'import prior; prior.load_dataset("procthor-10k", revision="ab3cacd0fc17754d4c080a3fd50b18395fae8647")'
```

This saves the dataset to cache. Set`--house-dir None` to train ObjectNav on this set.


## Oracle demonstrations

A scripted ObjectNav policy in source environment is available. This is optional and not necessary for reproducing our paper. To collect demonstrations:

```bash
python -m extreme_transfer.tasks.objectnav.oracle_demonstrations --total-steps 1000
```

