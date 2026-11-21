# Containers: Docker image and Apptainer SIF

The benchmark runs inside a container on the cluster. Two base images are published on
Docker Hub with CUDA, cuDNN, the system build toolchain, Vulkan loader, `git`, and `uv`:

| Image | Ubuntu | CUDA / cuDNN | Notes |
|---|---|---|---|
| `bungeeee/ubuntu22.04-cuda-uv` | 22.04 | 12.4.1 / 9.1 | **Recommended.** Matches the `cu128` PyTorch wheels the benchmark was validated with. |
| `bungeeee/ubuntu24.04-cuda-uv` | 24.04 | 13.0.2 / 9.14 | gcc-12 toolchain; use only if you need CUDA 13 and a matching driver (>= 580). |

Both images set `WORKDIR /workspace/project`, ship `uv` at `/usr/local/bin/uv`, and install
`libvulkan1`, `mesa-vulkan-drivers`, `libgl1`, `libegl1`, `xvfb`, `git-lfs`, `cmake` and the
Python dev headers. Neither contains Eden or RobotArena360: the environment is created with
`uv` inside a directory that is bind-mounted into the container, so the container image stays
generic and the venv lives on the host filesystem.

Requirements on the host: an NVIDIA driver new enough for the image's CUDA (12.4 needs
>= 550; the `cu128` torch wheels want >= 570), Apptainer >= 1.2 (or Docker), and ~6 GB of
scratch space for the image conversion.

## 1. Build the SIF

The simplest path is to convert the Docker Hub image directly:

```bash
export APPTAINER_CACHEDIR=/tmp/$USER/apptainer-cache APPTAINER_TMPDIR=/tmp/$USER/apptainer-tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
apptainer pull eden.sif docker://bungeeee/ubuntu22.04-cuda-uv:latest
```

Point the cache and temp directories at local disk, not NFS: the conversion unpacks about
5 GB of layers and takes around 9 minutes. The resulting `eden.sif` is about 4.6 GB and is
what `EDEN_CONTAINER` should point to.

Sanity-check the image against the node's GPU before installing anything:

```bash
apptainer exec --nv --no-home eden.sif nvidia-smi
apptainer exec --nv --no-home eden.sif bash -c 'nvcc --version | tail -1; uv --version; python3 --version'
# expected on the 22.04 image: Build cuda_12.4 ..., uv 0.9.x, Python 3.10.12
```

Use `--no-home` for these checks: with the home directory mounted, a login shell can pick up
a host-side Python or venv on `PATH` and report the wrong interpreter.

## 2. Create the Eden venv inside the container

The venv is created once, inside the container, in the Eden submodule (`<repo>/Eden`, which the
runner binds at `/workspace/project`). Eden needs Python 3.12 (the pinned `gs-nyx` 0.1.9 has no
3.13 wheels), so `uv` downloads its own
CPython 3.12 (the image's system Python is 3.10 on 22.04); keep that interpreter inside a bound
directory, otherwise the venv's `python` symlink points at a host path the container cannot see.
Run `uv sync` from the submodule's real path (bound at the same path) rather than from
`/workspace/project`: the venv then records host paths, so it also works outside the container
(`Eden/.venv/bin/python -m pytest ...`).

```bash
export RA360_ROOT=/path/to/RobotArena360   # with the submodule checked out: git submodule update --init
apptainer shell --nv --no-home \
  -B "$RA360_ROOT/Eden:/workspace/project" -B "$RA360_ROOT:$RA360_ROOT" \
  -B "$HOME/.cache/uv:$HOME/.cache/uv" \
  --env UV_CACHE_DIR="$HOME/.cache/uv" \
  --env UV_PYTHON_INSTALL_DIR="$RA360_ROOT/.uv-python" \
  eden.sif

# inside the container
cd "$RA360_ROOT/Eden"
uv sync --python 3.12 --extra nyx --extra all
source .venv/bin/activate
uv pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install -e "$RA360_ROOT"    # editable: source edits take effect immediately
```

Install RobotArena360 with its dependencies: they add the policy clients' wire encodings
(`json-numpy`, `msgpack-numpy`) that Eden's `all` extra leaves out, and nothing in Eden's
environment is downgraded. Use `-e` for RobotArena360. A plain `uv pip install .` copies a snapshot into site-packages
that shadows the checkout, and every later edit is silently ignored. `uv sync` without
`--inexact` removes packages that are not in Eden's lock file, RobotArena360 included, so
re-run the last line after any sync.

`UV_PYTHON_INSTALL_DIR` is only needed once, when the venv is created; the venv remembers
the interpreter path. `<repo>/.uv-python/` is git-ignored.

Eden pins the released `genesis-world==1.4.7`, so `uv sync` and a plain `pip install -e "./Eden[nyx,all]"`
resolve the same Genesis.

## 3. Run

`scripts/slurm/container_env.sh` wraps any command in the container with the binds and
the Vulkan setup the Nyx renderer needs (it writes an ICD file pointing at the NVIDIA
libraries that `--nv` injects, and creates `XDG_RUNTIME_DIR`). It activates
`/workspace/project/.venv` and runs the command from the RobotArena360 checkout. It also sets
`EDEN_ASSETS_DIR` (where Eden downloads robot and object assets) to `<repo>/.cache/eden_assets`:
Eden's default, `~/.cache/eden/assets`, is not persisted under `--no-home`.

```bash
export EDEN_CONTAINER=/path/to/eden.sif
export EDEN_ROOT=/path/to/Eden                                 # optional, default <repo>/Eden (the submodule)
export ROBOTARENA360_ASSETS=/path/to/RobotArena360_assets      # optional, default <repo>/RobotArena360_assets

bash scripts/slurm/container_env.sh ra360 list-scenes
bash scripts/slurm/container_env.sh ra360 run --policy gr00t --scenes droid820 --episodes 1 --host <server-node>
sbatch scripts/slurm/submit_benchmark.sbatch gr00t --host <server-node>
```

Extra host paths (checkpoints, a policy repository) go through `EXTRA_BINDS="-B /host:/host"`.
The policy server is never started by the runner; launch it separately, see
[POLICY_SERVERS.md](POLICY_SERVERS.md).

The first run compiles the gsplat CUDA extension (several minutes, cached in
`~/.cache/torch_extensions`) and Genesis kernels (cached in `~/.cache/genesis`). Bind those
cache directories if you run with `--no-home`, or the compilation repeats on every job;
`container_env.sh` already binds `~/.cache/uv`, `~/.nv/ComputeCache` and `~/.triton`.

Smoke test of the renderer inside the container, no assets or policy needed:

```bash
bash scripts/slurm/container_env.sh python /workspace/project/examples/recipes/rendering/minimal_nyx.py
```

## 4. Optional: a self-contained Docker image

For deployments without a shared filesystem, bake Eden and RobotArena360 into the image.
The venv then lives in the image at `/workspace/project/.venv`, and `EDEN_ROOT` is not
bound. The Eden checkout is the submodule's branch, cloned on its own.

```dockerfile
FROM bungeeee/ubuntu22.04-cuda-uv:latest

ARG EDEN_REF=main
ARG RA360_REF=main
ENV UV_PYTHON_INSTALL_DIR=/workspace/project/.uv-python \
    UV_CACHE_DIR=/opt/uv-cache \
    EDEN_ASSETS_DIR=/workspace/eden_assets

RUN git clone --depth 1 -b ${EDEN_REF} https://github.com/pcseanlo/Eden.git /workspace/project \
 && git clone --depth 1 -b ${RA360_REF} https://github.com/pcseanlo/RobotArena360.git /workspace/RobotArena360

WORKDIR /workspace/project
RUN uv sync --python 3.12 --extra nyx --extra all \
 && uv pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
      --index-url https://download.pytorch.org/whl/cu128 \
 && uv pip install -e /workspace/RobotArena360 \
 && rm -rf /opt/uv-cache

ENV PATH=/workspace/project/.venv/bin:$PATH
WORKDIR /workspace/RobotArena360
```

```bash
docker build -t robotarena360:latest .
docker run --rm --gpus all -v /path/to/RobotArena360_assets:/assets \
  -e ROBOTARENA360_ASSETS=/assets robotarena360:latest ra360 list-scenes
```

Convert the built Docker image to a SIF on the same machine:

```bash
apptainer build robotarena360.sif docker-daemon://robotarena360:latest
# or, after `docker push` to a registry:
apptainer pull robotarena360.sif docker://<registry>/robotarena360:latest
```

With a self-contained SIF, run with `--nv`, bind the assets and an output directory, and set
`VK_ICD_FILENAMES` the way `container_env.sh` does; the wrapper's venv activation and
`/workspace/project` bind are not needed.

Assets are not baked into either image: they are 4.1 GB and versioned separately
(`scripts/download_assets.sh`).

## Troubleshooting

- **`NVVM compilation failed` followed by Vulkan pipeline errors and a segfault** at scene
  build: the node's driver stack is not working for Vulkan. The same image runs on another
  node; try one before debugging the software. `minimal_nyx.py` reproduces it in a minute.
- **`vulkaninfo` fails or Nyx cannot create a device**: `--nv` did not expose
  `libGLX_nvidia.so`, so no ICD was written. Check `/.singularity.d/libs/` inside the
  container and the host's `/usr/share/vulkan/icd.d/nvidia_icd.json`.
- **`python: No such file or directory` when activating the venv**: the venv's interpreter
  lives outside the bound paths (see section 2). Bind `~/.local/share/uv` via `EXTRA_BINDS`
  or recreate the venv with `UV_PYTHON_INSTALL_DIR` inside `RA360_ROOT`.
- **`PermissionError: Cannot download assets into ...`**: `EDEN_ASSETS_DIR` points at a
  directory the job cannot write; point it at one it can (the wrapper's default is
  `<repo>/.cache/eden_assets`).
- **Traceback paths under `site-packages/robotarena360/`**: a non-editable install shadows
  the checkout; reinstall with `-e`.
- **Recording segfault in the video encoder thread**: the evaluator already forces the
  software H.264 encoder (`libx264`) because the NVENC probe races the renderer's CUDA
  work; make sure the image's ffmpeg build in PyAV has `libx264` (the base images do).
