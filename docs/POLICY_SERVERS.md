# Policy servers

`ra360 run` never launches a policy. Each VLA lives in its own repository with its own
Python environment and checkpoint, and talks to the evaluator over a socket. Start the
server first (on the same node or a reachable one), then run the benchmark with
`--policy <name>`; the runner probes `policy.host:policy.port` for up to
`policy.ready_timeout_s` seconds before it loads the first scene.

Ports below are the defaults in `configs/policies/<name>.yaml`; override with
`--port` / `--host` or `--set policy.port=...`. All commands were run from the policy's
repository root on a GPU distinct from the simulator (`CUDA_VISIBLE_DEVICES=1` or
`--device cuda:1`); the simulator itself uses GPU 0.

| Policy (`--policy`) | Repository | Checkpoint | Port |
|---|---|---|---|
| `gr00t` | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | `nvidia/GR00T-N1.7-DROID` | 5556 |
| `pi05` | [openpi](https://github.com/Physical-Intelligence/openpi) | `gs://openpi-assets/checkpoints/pi05_droid_jointpos` | 8020 |
| `pi05_vel` | openpi | `gs://openpi-assets/checkpoints/pi05_droid` | 8022 |
| `pi0_fast` | openpi | `gs://openpi-assets/checkpoints/pi0_fast_droid_jointpos` | 8030 |
| `molmoact2` | MolmoAct2 | DROID host server default | 8010 |
| `galaxea` | GalaxeaVLA | `checkpoints/g05-droid` | 8040 |
| `rldx` | [RLDX-1](https://github.com/RLWRLD/RLDX-1) | `RLWRLD/RLDX-1-MT-DROID` | 5557 |
| `cosmos3` | cosmos-framework | `nvidia/Cosmos3-Nano-Policy-DROID` | 8050 |

## Commands

GR00T N1.7 (DROID):

```bash
cd Isaac-GR00T
.venv/bin/python gr00t/eval/run_gr00t_server.py \
  --model-path nvidia/GR00T-N1.7-DROID --port 5556 \
  --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT --device cuda:1
```

pi0.5 DROID joint-position (the `pi05` config; `pi05_vel` and `pi0_fast` swap the config/dir pair):

```bash
cd openpi
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/serve_policy.py --port 8020 --seed 0 \
  policy:checkpoint --policy.config=pi05_droid_jointpos \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_droid_jointpos
# pi05_vel : --port 8022 --policy.config=pi05_droid          --policy.dir=gs://openpi-assets/checkpoints/pi05_droid
# pi0_fast : --port 8030 --policy.config=pi0_fast_droid_jointpos --policy.dir=gs://openpi-assets/checkpoints/pi0_fast_droid_jointpos
```

MolmoAct2 (DROID):

```bash
cd molmoact2
CUDA_VISIBLE_DEVICES=1 .venv/bin/python examples/droid/host_server_droid.py \
  --host 0.0.0.0 --port 8010 --dtype float32 --seed 0
```

Galaxea G0.5 (discrete action head):

```bash
cd GalaxeaVLA
CHECKPOINT_DIR=checkpoints/g05-droid POLICY_PORT=8040 POLICY_DEVICE=cuda:1 \
  bash experiments/droid/start_server.sh \
  model.model_arch.discrete_action=true model.model_arch.continuous_action=false
```

RLDX-1 (multi-task DROID; the runner pings it over ZeroMQ/msgpack, not plain TCP):

```bash
cd RLDX-1
.venv/bin/python rldx/eval/run_rldx_server.py --model-path RLWRLD/RLDX-1-MT-DROID \
  --embodiment-tag OXE_DROID --device cuda:1 --host 0.0.0.0 --port 5557 --strict --verbose
```

Cosmos3-Nano-Policy-DROID (served from the cosmos-framework container image):

```bash
cd cosmos-framework
apptainer exec --nv --cleanenv --pwd /workspace --env CUDA_VISIBLE_DEVICES=1 \
  --env HF_HOME=/workspace/.cache/huggingface --env PYTHONPATH=/workspace \
  --env PATH=/usr/local/bin:/workspace/.venv/bin:/usr/bin:/bin \
  --bind "$PWD:/workspace" \
  --bind "$PWD/.container_cache/huggingface:/workspace/.cache/huggingface" \
  --bind "$PWD/.container_venv:/workspace/.venv" \
  cosmos-framework_cu128.sif \
  python -m cosmos_framework.scripts.action_policy_server_robolab \
    --checkpoint-path nvidia/Cosmos3-Nano-Policy-DROID --host 0.0.0.0 --port 8050 --seed 0
```

## Eden-side adapters

The evaluator drives each server through the policy adapters in the Eden submodule
(`eden/extensions/policies/{pi,gr00t,molmoact2,galaxeavla,cosmos3}`). The RLDX-1 adapter
(`rldx_1`) is not in public Eden: `--policy rldx` needs an Eden checkout that carries it (the
lab's `robotarena360` branch), and the runner refuses it otherwise. Those
adapters own the observation packing (camera names, resolution, proprio layout) and the
action decoding (joint-position vs. velocity vs. EEF delta); the YAML policy block only
tunes the gripper handling on top of them.
