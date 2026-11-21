---
name: deploy-vla
description: Deploy a new VLA (Vision-Language-Action) policy into the RobotArena360 benchmark. Wires the Eden policy adapter (eden/extensions/policies/<name>/), then registers it in the evaluator, adds its configs/policies/<name>.yaml, updates the config-to-argv maps, tests and docs so `ra360 run --policy <name>` works end to end.
allowed-tools: Read, Grep, Glob, Bash, Edit, Write, Agent
argument-hint: <policy-name> [<policy-repo-or-server-path>]
---

You are an expert at deploying VLA policies into RobotArena360. You understand the two halves of
a deployment: the **Eden adapter** (a `PolicyBase` subclass that talks to the policy server and maps
observations/actions onto Eden terms) and the **RobotArena360 wiring** (registry, argparse, config
YAML, config-to-argv maps, tests, docs) that turns that adapter into a `ra360 run --policy <name>`
option. The existing deployments to copy from are `cosmos3` (WebSocket, msgpack), `pi` (WebSocket,
profiles), `gr00t` (ZMQ), `galaxea` (WebSocket), `molmoact2` (HTTP) and `rldx` (ZMQ).

# Deploy-VLA Skill — RobotArena360 Integration Guide

`$ARGUMENTS`: the first token is the policy name (snake_case, used as `--model <name>`,
`ra360 run --policy <name>`, the Eden package `eden/extensions/policies/<name>/`, and the config
file `configs/policies/<name>.yaml`). The optional second token is a path to the policy's repo or
server code, used to fill the fact sheet.

Repo roots (adjust if the checkout differs):

- RobotArena360: the directory containing this skill's `.claude/` (call it `$RA`).
- Eden: the submodule `$RA/Eden` (`pcseanlo/Eden` `main`, the RobotArena360 fork: public Eden + local
  fixes; venv at `$RA/Eden/.venv`). New adapters are committed on the fork's `main`.

Follow the steps below **in order**. Do not skip steps. Where a fact is ambiguous, ask the user
instead of guessing — a wrong gripper convention or control rate produces a run that silently
scores zero.

---

## Step 1: Parse arguments and confirm the plan

1. Derive `<policy_name>` and `<PolicyName>` (CamelCase class name, e.g. `mypolicy` → `MyPolicy`).
2. Check whether either half already exists:
   - `ls $RA/Eden/eden/extensions/policies/<policy_name>/`
   - `grep -n "<policy_name>" $RA/robotarena360/evaluator.py $RA/robotarena360/config.py`
   - `ls $RA/robotarena360/configs/policies/<policy_name>.yaml`
3. Tell the user which half will be created and which will be extended, then proceed.

---

## Step 2: Fill the fact sheet

Read `$RA/Eden/docs/guides/extending-policies.md` and `$RA/Eden/docs/guides/remote-policies.md`
before answering these. Then inspect the policy repo/server.

### 2.1 Transport and serialization

**How to discover:** grep the server for `websockets`, `msgpack`, `zmq`, `flask`, `fastapi`,
`json_numpy`, `uvicorn`. Look at how the server decodes a request and encodes a reply.

**Questions:**
- WebSocket + msgpack (openpi style)? → Template **WS** (copy `cosmos3`).
- HTTP + JSON / json_numpy? → Template **HTTP** (copy `molmoact2`; uses Eden's `ClientMixin`).
- ZMQ (REQ/REP, msgpack)? → Template **ZMQ** (copy `gr00t`).
- Anything else → stop and ask; do not invent a transport.

### 2.2 Observation schema

**How to discover:** the server's request parsing; the model's data config / modality json.

**Questions:**
- Exact payload keys for each image (e.g. `observation/exterior_image_1_left`), their resolution,
  dtype (uint8 vs float), channel order, and whether padding/resizing is done client- or
  server-side.
- Which cameras: one exterior, exterior + wrist, two exteriors + wrist? The benchmark provides
  `camera` (exterior), `wrist_camera`, and can mirror a second exterior `camera_2` (see how
  `cosmos3_exterior2` does it in `evaluator.py`).
- Proprio keys and layout: joint positions (7), gripper (1), EE pose? Units and ordering.
- Language key (`prompt`, `instruction`, `task_description`).

### 2.3 Action space

**Questions:**
- Absolute joint position, joint velocity, delta EE pose, or absolute EE pose? Dimension?
- Chunked? Predicted horizon vs executed horizon (`pred_action_horizon` / `exec_horizon`).
- Control frequency the policy was trained at (DROID policies: 15 Hz; the benchmark's Franka plant
  is 50 Hz with `decimation=5`, and `policy_action_period_s` sets how often the policy is queried).
- **Gripper convention — THIS IS CRITICAL.** What does the server emit: 0 = open / 1 = closed,
  or the reverse, continuous or binary? Eden's convention is **> 0 = CLOSE**. Write the mapping
  down explicitly; the adapter's `unpack_actions` docstring must state it.

### 2.4 Server lifecycle

**Questions:**
- Launch command, model id / checkpoint, default port. Existing ports: 8000 (pi/cosmos3 upstream),
  8010 molmoact2, 8020/8022/8030 pi variants, 8040 galaxea, 8050 cosmos3 (benchmark), 5555/5556
  gr00t, 5557 rldx. Pick an unused one.
- Readiness: is a bare TCP connect enough (`probe.py:is_ready` default) or does it need a ping
  message (rldx does)?
- First-inference latency (JIT/compile): if > 20 s over WebSocket, keep `ws_ping_timeout=None`.

### 2.5 Embodiment

**Questions:**
- Franka (DROID) only, WidowX (Bridge) only, or both? Almost all benchmark policies are Franka-only
  and require the wrist camera; the evaluator validates this per model.
- Is the 7-DoF joint-position adapter (`JointPositionAdapter` in
  `eden/extensions/policies/pi/adapters.py`) sufficient, or does the policy need the EE / velocity
  adapters from the same file?

---

## Step 3: Wire the Eden adapter

Target: `$RA/Eden/eden/extensions/policies/<policy_name>/{__init__.py,policy.py}`.
Reference implementation to read in full before writing: `eden/extensions/policies/cosmos3/policy.py`.

Rules that apply to every template:

- Subclass `PolicyBase` (`eden/extensions/policies/base.py`). Implement the three abstract
  classmethods/methods: `action_options()`, `observation_options()`, `step(obs)`.
- **Lazy-import heavy or optional deps inside `__init__`** (`openpi_client`, `zmq`, torch models).
  `tests/test_onnx_lazy_import.py` in Eden fails on eager imports. For WebSocket use
  `from eden.extensions.policies.openpi_ws import WebsocketClientPolicy` (it adds `ping_timeout`;
  the upstream openpi client does not accept it).
- Vision observation groups must be their own `ObservationGroupOptions` with
  `concatenate_terms=False` (image tensors cannot be concatenated with proprio).
- Action keys returned by `step()` must equal the keys of `action_options()`.
- Configurable knobs are class attributes, set via `<PolicyName>.configure(...)`.
- Keep an action-chunk `collections.deque`; clear it in `reset()`/`set_task()`.
- Do **not** add `@POLICY_REGISTRY.register()` — VLA adapters are selected by RobotArena360's own
  registry, not Eden's CLI registry.

### Template WS (WebSocket + msgpack, copy of cosmos3)

This template predates Eden's policy-client refactor (eden#1244: `ClientMixin` /
`SetupClientMixin`, transports, adapters bound to the env, gripper decisions in the env's
`GripperDecisionController`). Its imports and adapter arguments no longer match the target Eden;
model a new client on the current `cosmos3/policy.py` or `galaxeavla/` there instead.

```python
"""<PolicyName> client policy for RobotArena360 (WebSocket, msgpack-numpy).

Wire protocol: <describe request keys / response key here>.
Gripper: server emits <convention>; Eden expects > 0 = CLOSE, mapped in unpack_actions().
"""
from __future__ import annotations

import collections
from typing import TYPE_CHECKING

import numpy as np
import torch

from eden.extensions.policies.base import PolicyBase
from eden.extensions.policies.pi.adapters import JointPositionAdapter

if TYPE_CHECKING:
    from eden.options.managers.actions import ActionTermOptions
    from eden.options.managers.observations import ObservationGroupOptions


class <PolicyName>(PolicyBase):
    # -- connection --
    host: str = "localhost"
    port: int = <default_port>
    api_key: str | None = None
    ws_ping_timeout: float | None = None  # None: no pong timeout (slow first inference)
    # -- inference --
    task_description: str = "pick up the object"
    pred_action_horizon: int = <N>
    exec_horizon: int = <M>
    image_size: tuple[int, int] = (<H>, <W>)
    # -- cameras --
    primary_camera_name: str = "camera"
    wrist_camera_name: str = "wrist_camera"
    secondary_camera_name: str | None = None
    # -- embodiment --
    entity_name: str = "robot"
    arm_dofs_name: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7")
    gripper_entity_name: str | None = None
    gripper_dof_name: str = "left_driver_joint"
    gripper_close_pos: float = 0.8
    gripper_n_dofs: int = 2
    gripper_threshold: float = 0.5
    debug_gripper: bool = False

    def __init__(self, env, options):
        super().__init__(env, options)
        if self.exec_horizon > self.pred_action_horizon:
            raise ValueError("exec_horizon must be <= pred_action_horizon")
        from openpi_client import image_tools  # lazy: optional dependency
        from eden.extensions.policies.openpi_ws import WebsocketClientPolicy

        self._image_tools = image_tools
        self._client = WebsocketClientPolicy(
            host=self.host, port=self.port, api_key=self.api_key, ping_timeout=self.ws_ping_timeout
        )
        self._action_plan: collections.deque[np.ndarray] = collections.deque()
        self._adapter = JointPositionAdapter(
            n_arm=7,
            entity_name=self.entity_name,
            arm_dofs_name=list(self.arm_dofs_name),
            gripper_broadcast_dofs=self.gripper_n_dofs,
            gripper_threshold=self.gripper_threshold,
            gripper_close_value=1.0,
            gripper_open_value=0.0,
            debug_gripper=self.debug_gripper,
        )

    def set_task(self, task_description: str) -> None:
        self.task_description = task_description
        self._action_plan.clear()
        self._adapter.reset()

    def reset(self, envs_idx=None) -> None:
        self._action_plan.clear()
        self._adapter.reset()

    @classmethod
    def observation_options(cls, camera_name="camera", wrist_camera_name="wrist_camera",
                            secondary_camera_name=None, arm_entity_name="robot", arm_dofs_name=None,
                            gripper_entity_name=None, gripper_dof_name="left_driver_joint",
                            gripper_close_pos=0.8, **_) -> dict[str, "ObservationGroupOptions"]:
        # Copy the body of Cosmos3Policy.observation_options and adjust group names/keys.
        ...

    @classmethod
    def action_options(cls, entity_name="robot", arm_dofs_name=None, gripper_entity_name=None,
                       gripper_dof_name="left_driver_joint", gripper_close_pos=0.8,
                       **_) -> dict[str, "ActionTermOptions"]:
        # Copy the body of Cosmos3Policy.action_options (ImplicitPDController arm + scaled gripper).
        ...

    def pack_observations(self, obs) -> dict:
        # obs["image"]["rgb"], obs["wrist_image"]["rgb"], obs["proprio"] -> server payload keys.
        ...

    def unpack_actions(self, raw_action: np.ndarray) -> dict[str, torch.Tensor]:
        # raw_action: (8,) = [joint_pos(7), gripper(1)] in Eden's > 0 = CLOSE convention.
        return self._adapter(raw_action, env=self.env)

    def step(self, obs) -> dict[str, torch.Tensor]:
        if not self._action_plan:
            response = self._client.infer(self.pack_observations(obs))
            chunk = np.asarray(response["<action_key>"])
            if chunk.ndim == 1:
                chunk = chunk[None]
            if len(chunk) < self.exec_horizon:
                raise RuntimeError(f"server returned {len(chunk)} actions, exec_horizon={self.exec_horizon}")
            self._action_plan.extend(chunk[: min(self.exec_horizon, self.pred_action_horizon, len(chunk))])
        return self.unpack_actions(self._action_plan.popleft())
```

`__init__.py`:

```python
from eden.extensions.policies.<policy_name>.policy import <PolicyName>

__all__ = ["<PolicyName>"]
```

### Template HTTP (json / json_numpy, copy of molmoact2)

Use `class <PolicyName>(ClientMixin, PolicyBase, ConfigurableMixin[ClientOptions])` exactly as
`molmoact2/policy.py` does — `ClientMixin` **must** come before `PolicyBase` in the bases (see the
`base.py` docstring for the MRO and typing rationale). Set
`act_endpoint`, `reset_endpoint`, `set_task_endpoint`, `request_timeout`, implement
`pack_observations` / `unpack_actions`; `ClientMixin.step()` handles batching and the action queue.

### Template ZMQ (copy of gr00t)

Copy the socket handling from `eden/extensions/policies/gr00t/policy.py`; keep `zmq` imports lazy.

### Eden-side validation (all must hold)

- [ ] `python -c "import eden.extensions.policies.<policy_name>.policy"` succeeds **without** the
      policy's optional dependency installed (lazy imports).
- [ ] `<PolicyName>.action_options(...)` keys == keys returned by `step()`.
- [ ] Image groups use `concatenate_terms=False`.
- [ ] Gripper convention documented in `unpack_actions` docstring and verified against the server.
- [ ] `cd $RA/Eden && .venv/bin/python -m pytest tests/extensions/policies/<policy_name> -q` (add the
      adapter's tests next to the existing ones, e.g. `tests/extensions/policies/gr00t/`)

---

## Step 4: Wire RobotArena360

All paths below are relative to `$RA`. Find each anchor with `grep -n` — line numbers drift.

### 4.1 `robotarena360/evaluator.py`

| # | Anchor | Change |
|---|---|---|
| 1 | imports block `from eden.extensions.policies...` (top of file) | `from eden.extensions.policies.<policy_name>.policy import <PolicyName>` |
| 2 | `POLICY_REGISTRY: dict[str, type[PolicyBase]]` | add `"<policy_name>": <PolicyName>,` — this makes `--model <policy_name>` a valid argparse choice |
| 3 | `POLICY_DEFAULT_PORTS` | add the default port |
| 4 | `FRANKA_50HZ_POLICY_MODELS` | add the name if it runs the 50 Hz Franka plant (every DROID policy does). Omitting it drops to `decimation=16` and breaks the default `--render-cadence action` |
| 5 | `policy_action_period_s` selection (search `policy_action_period_s =`) | add a branch only if the query period is not the 0.064 s default (galaxea 1/15, rldx 1/10) |
| 6 | `def build_action_obs_options(` | add `elif model == "<policy_name>":` before the final `else: raise ValueError`. Choose camera names (`"camera"`, `"wrist_camera"`, optional `secondary_camera_name`), enforce franka/wrist requirements, pass arm/gripper entity kwargs from `robot_cfg`. New kwargs go into the signature **and** the call site (search `build_action_obs_options(`) |
| 7 | `def build_policy(` | add `if model == "<policy_name>": return <PolicyName>(env=env, options=<PolicyName>.configure(host=host, port=port, task_description=task_description, ...))` before the final `raise ValueError`. New kwargs go into the signature **and** the call site (search `policy = build_policy(`) |
| 8 | argparse per-policy flag blocks (search `--cosmos3-` / `--galaxea-`) | add `--<policy_name>-*` flags for every knob exposed in the YAML |
| 9 | model validation block (search `args.model == "cosmos3" and`, the `parser.error` checks after argparse) | add franka-only / wrist-required checks and "flag X only valid with `--model <policy_name>`" |
| 10 | Optional: `resolve_sim_timing`, `resolve_franka_arm_gain_profile`, `build_robot`, `resolve_arm_controller_kind`, exterior-camera setup (`cosmos3_exterior2`), `read_gripper_snapshot`, startup telemetry prints | only if the policy needs non-default timing, gains, robot class, controller kind, a second exterior view, or different gripper diagnostics |

### 4.2 `robotarena360/config.py`

- `POLICY_MODEL_NAMES`: add `"<policy_name>": "<policy_name>"` (or alias to an existing model).
- `SECTION_PREFIXES`: add `"policy.<policy_name>": "<policy_name>"` if the YAML has a nested
  `policy.<policy_name>:` block. Without it `build_argv` raises `ConfigError: no flag prefix`.
- Check `UNDERSCORE_FLAGS` / `BOOL_FLAGS` if any new flag uses underscores or is a boolean switch.

### 4.3 `robotarena360/configs/policies/<policy_name>.yaml` (new)

```yaml
# <Model name> served by <server package>.
# Reference server command (started by the user, see docs/POLICY_SERVERS.md):
#   <launch command> --port <port>
policy:
  port: <port>
  ready_timeout_s: 1800
  <policy_name>:                    # -> --<policy_name>-*
    <knob>: <value>
  pi_droid:
    temporal_ensemble_steps: 0      # emitted unconditionally by the reference launcher
  extra_args: ["--robot", "franka"] # franka-only policies
# render: / physics: overrides only if validated for this policy (see cosmos3.yaml)
```

The file ships automatically via the `package-data` glob in `pyproject.toml`.

### 4.4 Other runner files

- `robotarena360/probe.py` `is_ready`: add a branch if a bare TCP connect is not a valid readiness
  check.
- `robotarena360/cli.py` `--policy` help string: append the name (documentation only).
- `robotarena360/scoring/report.py` `POLICY_COLORS`: optional plot color.

### 4.5 Tests

- `tests/test_config_reference.py::test_policy_blocks_map_to_policy_flags`: add a `cases` entry
  asserting `--model`, `--port`, each `--<policy_name>-*` flag, and `--robot franka` if applicable.
- `tests/test_world_lab_evaluate_placement.py::_install_sim_stubs`: add
  `"eden.extensions.policies.<policy_name>.policy": ["<PolicyName>"]` to `stub_attrs`. Every symbol
  `evaluator.py` imports from Eden must be stubbed here or the module fails to import.
- Same file, the timing test that enumerates `{"pi","gr00t",...} -> (0.004, 4, 5)`: add the name
  if step 4.1 #4 applied.

### 4.6 Docs

- `docs/POLICY_SERVERS.md`: add a row to the server table (model id, port) and the launch command;
  extend the "Eden-side adapters" list.
- `README.md` "Run the benchmark": add the policy to the supported list.

---

## Step 5: Verify

Run in this order; stop and fix at the first failure.

```bash
# 1. Eden adapter imports and lazy-import hygiene
cd $RA/Eden && .venv/bin/python -c "import eden.extensions.policies.<policy_name>.policy as m; print(m.<PolicyName>)"

# 2. Config -> argv (no GPU, no server)
cd $RA && Eden/.venv/bin/python -m pytest tests/test_config_reference.py -q
ra360 show-config --policy <policy_name>
ra360 run --policy <policy_name> --dry-run          # argv must contain --model <policy_name>

# 3. Evaluator module still imports under the sim stubs
Eden/.venv/bin/python -m pytest tests/test_world_lab_evaluate_placement.py -q

# 4. Live smoke test against the running server (needs GPU node + assets)
ra360 run --policy <policy_name> --scenes droid2 --episodes 1 --host <server-node> --port <port>
```

For step 4, confirm in the console: the policy connected, the first inference returned a chunk
of the expected length, the gripper closes when the server says close (watch the
`[gripper]` debug lines with `debug_gripper=True`), and an episode directory appeared under
`results/<run>/<policy_name>/`.

---

## Step 6: Report to the user

1. **Files created / modified** — Eden side and RobotArena360 side, as two lists.
2. **Key decisions** — transport template, cameras, action space, gripper mapping, port, control
   rate, and anything assumed rather than confirmed.
3. **Manual follow-ups** as checkboxes: launch the server, run the live smoke test, tune any
   per-policy knobs, add the policy to the slurm launcher if used.
4. **Next steps** — full benchmark run command.

---

## Reference: critical conventions

- **Gripper:** clients forward the server's raw gripper scalar and the env's gripper term
  (`GripperDecisionController`, built by the policy's `action_options`) decides open/close with
  its input convention (`closedness` / `openness` / `sign`), threshold or hysteresis. Settings the
  policy is configured with must also reach `build_action_obs_options`, or the policy's
  `check_env_gripper_term` refuses the env. The weld follows the same decision.
- **Cameras:** exterior is `camera`, wrist is `wrist_camera`; a mirrored second exterior is
  `camera_2` created in the evaluator when a `<policy>_exterior2` style flag asks for it.
- **Timing:** Franka plant `sim_dt=0.004`, `decimation=5` (50 Hz) via `FRANKA_50HZ_POLICY_MODELS`;
  the policy steps on a separate clock every `policy_action_period_s` (1/15 s for the DROID
  clients pi, GalaxeaVLA and GR00T, 0.1 s for RLDX, otherwise 0.064 s).
- **Config root:** `splat_options` is a root field of `EdenNyxSplatConfig` / `EdenSplatRLConfig`,
  never under `scene_options`.
- **Install:** RobotArena360 must be installed editable into Eden's venv; a traceback path under
  `site-packages/robotarena360` means a stale copy is being run.

## Examples to reference

| Task | File |
|---|---|
| WebSocket adapter, concat views, chunked joint actions | `$RA/Eden/eden/extensions/policies/cosmos3/policy.py` |
| Profiles + temporal ensembling | `$RA/Eden/eden/extensions/policies/pi/policy.py`, `pi/setups.py` |
| HTTP `ClientMixin` adapter | `$RA/Eden/eden/extensions/policies/molmoact2/policy.py` |
| ZMQ adapter | `$RA/Eden/eden/extensions/policies/gr00t/policy.py` |
| Joint / EE adapters, DROID gripper term | `$RA/Eden/eden/extensions/policies/adapters.py` |
| Transports and serializers (WebSocket, ZMQ, HTTP) | `$RA/Eden/eden/utils/policy_client/` |
| Evaluator wiring for a full policy | `$RA/robotarena360/evaluator.py` (search `cosmos3`) |
| Policy YAML | `$RA/robotarena360/configs/policies/cosmos3.yaml` |
| Policy design doc | `$RA/Eden/docs/guides/extending-policies.md` |

## Checklist: before declaring success

- [ ] Fact sheet complete; gripper convention and control rate confirmed, not guessed.
- [ ] Eden adapter imports lazily; abstract methods implemented; action keys match.
- [ ] `POLICY_REGISTRY`, `POLICY_DEFAULT_PORTS`, `FRANKA_50HZ_POLICY_MODELS` updated.
- [ ] `build_action_obs_options` and `build_policy` branches added, call sites updated.
- [ ] `POLICY_MODEL_NAMES` and `SECTION_PREFIXES` updated; YAML added.
- [ ] `test_config_reference.py` case and placement-test stub added; both test files pass
      (except the two known unrelated failures).
- [ ] `ra360 run --policy <name> --dry-run` emits `--model <name>` and the new flags.
- [ ] `docs/POLICY_SERVERS.md` and README updated.
- [ ] Live one-episode smoke test done, or listed as a manual follow-up with the exact command.
