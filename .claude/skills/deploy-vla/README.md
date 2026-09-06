# deploy-vla

Claude Code skill that deploys a new VLA policy into RobotArena360: it wires the Eden adapter,
then registers the policy in the evaluator, adds its config YAML, updates the config-to-argv maps,
tests and docs, so that `ra360 run --policy <name>` works.

## Quick start

```
/deploy-vla mypolicy                       # name only; the skill asks for the facts it needs
/deploy-vla mypolicy /path/to/policy/repo  # lets the skill read the server code for the fact sheet
```

## What it does

1. Parses the name and checks what already exists on both sides.
2. Fills a fact sheet: transport, observation keys, action space, gripper convention, port,
   readiness, embodiment. Asks rather than guesses.
3. Generates `eden/extensions/policies/<name>/{__init__.py,policy.py}` from the matching
   template (WebSocket / HTTP / ZMQ), following `docs/extending_policies.md`.
4. Wires RobotArena360: `evaluator.py` (`POLICY_REGISTRY`, ports, 50 Hz set,
   `build_action_obs_options`, `build_policy`, argparse, validation), `config.py`
   (`POLICY_MODEL_NAMES`, `SECTION_PREFIXES`), `configs/policies/<name>.yaml`, `probe.py` if
   needed, tests, `docs/POLICY_SERVERS.md`, README.
5. Verifies: adapter import, config→argv tests, `--dry-run`, placement-test stubs, then a live
   one-episode smoke test if a server and GPU node are available.
6. Reports files, decisions, and manual follow-ups.

## Files the skill touches

```
Eden/eden/extensions/policies/<name>/__init__.py        (new)
Eden/eden/extensions/policies/<name>/policy.py          (new)
RobotArena360/robotarena360/evaluator.py                (registry, ports, timing set, obs/action, build_policy, flags)
RobotArena360/robotarena360/config.py                   (POLICY_MODEL_NAMES, SECTION_PREFIXES)
RobotArena360/robotarena360/configs/policies/<name>.yaml (new)
RobotArena360/robotarena360/probe.py                    (only if readiness needs a ping)
RobotArena360/tests/test_config_reference.py            (cases entry)
RobotArena360/tests/test_world_lab_evaluate_placement.py (stub table)
RobotArena360/docs/POLICY_SERVERS.md, README.md
```

## Things it will ask you

| Fact | Why it matters |
|---|---|
| Transport (WebSocket / HTTP / ZMQ) | selects the adapter template |
| Image keys, resolution, which cameras | observation groups and payload |
| Action layout, horizon, control rate | chunk queue, `FRANKA_50HZ_POLICY_MODELS`, query period |
| Gripper convention | Eden expects `> 0 = CLOSE`; wrong mapping never grasps |
| Port and launch command | `POLICY_DEFAULT_PORTS`, YAML, `docs/POLICY_SERVERS.md` |

## Troubleshooting

- `argparse: invalid choice` for `--model` → the name is missing from `POLICY_REGISTRY`.
- `ConfigError: no flag prefix for config section policy.<name>` → add it to `SECTION_PREFIXES`.
- `ConfigError: config not found` → `configs/policies/<name>.yaml` missing (or package not editable).
- Placement tests fail to import → add the new Eden class to the stub table.
- `parser.error` about `--render-cadence action` → add the model to `FRANKA_50HZ_POLICY_MODELS`.
- Traceback path under `site-packages/robotarena360` → stale non-editable install; reinstall with `-e`.
