# Troubleshooting

## `libOpenGL.so.0` is missing

```bash
conda install anaconda::libopengl
```

## Git LFS is missing

```bash
conda install anaconda::git-lfs
```

## Habitat cannot create an EGL context

First remove an inherited vendor override:

```bash
unset __EGL_VENDOR_LIBRARY_DIRS
```

Then confirm `eglinfo` sees the GPU. On headless machines, mismatched system NVIDIA drivers and Conda Mesa/GL packages are the usual cause; resolve that at the environment level before changing application code.

## W&B fails while importing TensorBoard protobufs

Update the existing environment from the pinned manifest:

```bash
conda env update -n extreme -f environment.yml
```

The manifest pins the TensorBoard, protobuf, and W&B versions. Pass `--no-track` to log source training to TensorBoard locally.
