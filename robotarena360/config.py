"""YAML benchmark configuration -> evaluator command line.

The evaluator (:mod:`robotarena360.evaluator`) keeps its 200-flag argparse interface
unchanged; this module owns the readable layer on top of it:

* load ``configs/benchmark_default.yaml``, then the selected visual profile
  (``configs/visual/<name>.yaml``), then the policy block
  (``configs/policies/<name>.yaml``), then the git-ignored machine-local
  ``configs/local.yaml`` if present, then an optional user file, then ``--set``
  overrides. Later layers win, dictionaries merge recursively.
* expand ``${ENV_VAR}`` and ``${section.key}`` references.
* translate the merged configuration into the evaluator ``argv`` for one scene.

Mapping rule: a leaf at ``section.sub.key`` becomes ``--<prefix>-<sub>-<key>`` with
underscores turned into dashes, where ``prefix`` comes from :data:`SECTION_PREFIXES`.
Flags that the evaluator spells with underscores are listed in
:data:`UNDERSCORE_FLAGS`; booleans with an explicit negative form are in
:data:`BOOL_FLAGS`. Keys the runner consumes itself (scene list, output root, visual
profile name, ...) are listed in :data:`RUNNER_ONLY_KEYS` and never reach argparse.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Mapping
from typing import Any

import yaml

from robotarena360 import paths as ra_paths

# Shipped with the package so non-editable installs find them; the repository keeps a
# top-level `configs` symlink to this directory.
CONFIGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
DEFAULT_CONFIG = "benchmark_default.yaml"
# Machine-local settings (asset location, output root, server host), merged after the
# policy block and before --config / --set so they apply to every run. Looked up in order:
# $RA360_LOCAL_CONFIG, <configs>/local.yaml (editable installs), ~/.config/robotarena360/local.yaml.
LOCAL_CONFIG = "local.yaml"
LOCAL_CONFIG_ENV = "RA360_LOCAL_CONFIG"


def local_config_path() -> str | None:
    candidates = [
        os.environ.get(LOCAL_CONFIG_ENV),
        os.path.join(CONFIGS_DIR, LOCAL_CONFIG),
        os.path.join(os.path.expanduser("~"), ".config", "robotarena360", LOCAL_CONFIG),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None

# Evaluator model name for each policy config (the pi family shares one adapter).
POLICY_MODEL_NAMES = {
    "pi05": "pi",
    "pi05_vel": "pi",
    "pi0_fast": "pi",
    "gr00t": "gr00t",
    "molmoact2": "molmoact2",
    "galaxea": "galaxea",
    "rldx": "rldx",
    "cosmos3": "cosmos3",
}

# Config section (dotted) -> flag prefix. Longest match wins.
SECTION_PREFIXES: dict[str, str] = {
    "assets": "",
    "physics": "",
    "render": "",
    "render.shadow": "nyx-shadow",
    "render.operation_surface": "nyx-operation-surface",
    "nyx": "nyx",
    "recording": "",
    "sysid": "sysid",
    "scoring": "score",
    "policy": "",
    "policy.gr00t": "gr00t",
    "policy.pi_droid": "pi-droid",
    "policy.molmoact2": "molmoact2",
    "policy.galaxea": "galaxea",
    "policy.rldx": "rldx",
    "policy.cosmos3": "cosmos3",
}

# Keys consumed by the runner, never emitted as flags.
RUNNER_ONLY_KEYS = {
    "run",
    "assets.root",
    "render.visual_profile",
    "scoring.min_episodes",
    "policy.name",
    "policy.ready_timeout_s",
    "policy.extra_args",
    "extra_args",
}

# Flags the evaluator spells with underscores instead of dashes.
UNDERSCORE_FLAGS = {
    "max_steps",
    "no_wrist",
    "operation_surface_json",
    "operation_surface_render_receiver_json",
    "rec_dir",
    "scene_data_dir",
    "scene_name",
    "scene_scale",
    "scene_type",
    "sdf_cell_size",
    "sim_substeps",
    "splat_backend",
    "viser_port",
    "z_plane",
    "z_plane_offset",
}

# Booleans with an explicit negative flag: dotted key -> (true flag, false flag).
BOOL_FLAGS: dict[str, tuple[str | None, str | None]] = {
    "physics.use_weld": ("--use-weld", "--no-weld"),
    "scoring.task": ("--score-task", "--no-score-task"),
    "physics.object_collision_decimate": ("--object-collision-decimate", "--no-object-collision-decimate"),
    "physics.init_collision.correction": ("--init-collision-correction", "--no-init-collision-correction"),
    "physics.object_settle.on_reset": ("--object-settle-on-reset", "--no-object-settle-on-reset"),
    "physics.object_settle.hold_until_rest": (
        "--object-settle-hold-until-rest",
        "--no-object-settle-hold-until-rest",
    ),
    "nyx.denoise": ("--nyx-denoise", "--no-nyx-denoise"),
    "nyx.point_shadow": ("--nyx-point-shadow", "--no-nyx-point-shadow"),
    "nyx.robot_material_correction": ("--nyx-robot-material-correction", "--no-nyx-robot-material-correction"),
    "nyx.render_operation_surface": ("--nyx-render-operation-surface", "--no-nyx-render-operation-surface"),
    "render.shadow.cache_main_background": ("--nyx-shadow-cache-main-background", "--no-nyx-shadow-cache-main-background"),
}

_REF = re.compile(r"\$\{([A-Za-z0-9_.]+)\}")


class ConfigError(ValueError):
    pass


# --------------------------------------------------------------------------- loading


def load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping")
    return dict(data)


def deep_merge(base: Mapping, override: Mapping) -> dict:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def get_path(cfg: Mapping, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def set_path(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def parse_override(text: str) -> tuple[str, Any]:
    """``a.b.c=value`` with the value parsed as YAML (``true``, ``0.5``, ``[a, b]``)."""
    if "=" not in text:
        raise ConfigError(f"--set expects key=value, got {text!r}")
    key, raw = text.split("=", 1)
    key = key.strip()
    if not key:
        raise ConfigError(f"--set has an empty key: {text!r}")
    return key, yaml.safe_load(raw) if raw.strip() != "" else None


def _config_file(name_or_path: str, subdir: str | None = None) -> str:
    if os.path.isfile(name_or_path):
        return name_or_path
    candidates = []
    if subdir:
        candidates.append(os.path.join(CONFIGS_DIR, subdir, name_or_path))
        candidates.append(os.path.join(CONFIGS_DIR, subdir, f"{name_or_path}.yaml"))
    candidates.append(os.path.join(CONFIGS_DIR, name_or_path))
    candidates.append(os.path.join(CONFIGS_DIR, f"{name_or_path}.yaml"))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise ConfigError(f"config not found: {name_or_path} (looked under {CONFIGS_DIR})")


def load_config(
    policy: str | None = None,
    user_config: str | None = None,
    overrides: list[str] | None = None,
    base: str = DEFAULT_CONFIG,
) -> dict:
    """Merge base < visual profile < policy < user file < --set overrides, then expand refs."""
    cfg = load_yaml(_config_file(base))
    user_cfg = load_yaml(_config_file(user_config)) if user_config else {}
    override_pairs = [parse_override(item) for item in (overrides or [])]

    # Resolve the policy and visual profile names *before* merging their blocks, so a
    # user file or --set can select them.
    probe = deep_merge(cfg, user_cfg)
    for key, value in override_pairs:
        set_path(probe, key, value)
    policy_name = policy or get_path(probe, "policy.name")
    if not policy_name:
        raise ConfigError("no policy selected: pass --policy or set policy.name")
    visual_profile = get_path(probe, "render.visual_profile")

    if visual_profile:
        cfg = deep_merge(cfg, load_yaml(_config_file(str(visual_profile), "visual")))
    cfg = deep_merge(cfg, load_yaml(_config_file(policy_name, "policies")))
    set_path(cfg, "policy.name", policy_name)
    local_path = local_config_path()
    if local_path:
        cfg = deep_merge(cfg, load_yaml(local_path))
    cfg = deep_merge(cfg, user_cfg)
    for key, value in override_pairs:
        set_path(cfg, key, value)

    # Fill in the asset location when the config leaves it to the resolver, so
    # ${assets.root} references and show-config see the effective path.
    if not get_path(cfg, "assets.root"):
        try:
            set_path(cfg, "assets.root", ra_paths.resolve_assets_root(None))
        except FileNotFoundError:
            pass  # reported by the command that actually needs the assets

    scenes_file = get_path(cfg, "run.scenes_file")
    if not get_path(cfg, "run.scenes") and scenes_file:
        scenes_cfg = load_yaml(_config_file(str(scenes_file), "scenes"))
        set_path(cfg, "run.scenes", list(scenes_cfg.get("scenes", [])))

    return expand_references(cfg)


def expand_references(cfg: dict) -> dict:
    """Expand ``${ENV}`` and ``${dotted.key}`` in every string leaf (a few passes)."""

    def expand(value: Any, depth: int = 0) -> Any:
        if isinstance(value, str):
            def repl(match: re.Match) -> str:
                name = match.group(1)
                if name in os.environ:
                    return os.environ[name]
                ref = get_path(cfg, name)
                if ref is None:
                    if "." not in name and name.upper() == name:
                        raise ConfigError(f"environment variable {name} is not set (referenced as ${{{name}}})")
                    raise ConfigError(f"unresolved reference ${{{name}}}")
                return str(ref)
            new = _REF.sub(repl, value)
            if new != value and depth < 5 and _REF.search(new):
                return expand(new, depth + 1)
            return new
        if isinstance(value, dict):
            return {k: expand(v, depth) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v, depth) for v in value]
        return value

    return expand(cfg)


# --------------------------------------------------------------------------- argv


def _flag_name(dotted_leaf: str, section: str) -> str:
    """``section`` is the dotted path of the containing mapping; leaf is the key."""
    # longest matching prefix from SECTION_PREFIXES
    matches = [s for s in SECTION_PREFIXES if section == s or section.startswith(s + ".")]
    if not matches:
        raise ConfigError(f"no flag prefix for config section {section!r} (key {dotted_leaf!r})")
    best = max(matches, key=len)
    prefix = SECTION_PREFIXES[best]
    tail = section[len(best):].strip(".")
    tail_parts = tail.split(".") if tail else []
    parts = [p for p in [prefix, *tail_parts, dotted_leaf] if p]
    if len(parts) == 1 and parts[0] in UNDERSCORE_FLAGS:
        return "--" + parts[0]
    return "--" + "-".join(p.replace("_", "-") for p in parts)


def _format(value: Any) -> str:
    if isinstance(value, float):
        text = repr(value)
        return text
    return str(value)


def section_argv(cfg: Mapping, section: str) -> list[str]:
    """Emit flags for one top-level or nested section, depth first, in config order."""
    argv: list[str] = []
    node = get_path(cfg, section)
    if not isinstance(node, Mapping):
        return argv
    for key, value in node.items():
        dotted = f"{section}.{key}"
        if dotted in RUNNER_ONLY_KEYS or section in RUNNER_ONLY_KEYS:
            continue
        if isinstance(value, Mapping):
            argv += section_argv(cfg, dotted)
            continue
        if value is None:
            continue
        if isinstance(value, bool):
            if dotted in BOOL_FLAGS:
                true_flag, false_flag = BOOL_FLAGS[dotted]
                chosen = true_flag if value else false_flag
                if chosen:
                    argv.append(chosen)
            elif value:
                argv.append(_flag_name(key, section))
            continue
        if isinstance(value, (list, tuple)):
            argv.append(_flag_name(key, section))
            argv += [_format(v) for v in value]
            continue
        argv += [_flag_name(key, section), _format(value)]
    return argv


def build_argv(cfg: Mapping, scene: str, rec_dir: str, assets_root: str | None = None) -> list[str]:
    """Full evaluator argv for one scene of the merged configuration."""
    assets_root = ra_paths.resolve_assets_root(assets_root or get_path(cfg, "assets.root"))
    scene_paths = ra_paths.ScenePaths(assets_root, scene)
    policy_name = get_path(cfg, "policy.name")
    model = POLICY_MODEL_NAMES.get(policy_name, policy_name)

    argv: list[str] = [
        "--scene-root", scene_paths.scene_root,
        "--scene_name", scene,
    ]
    argv += section_argv(cfg, "assets")
    argv += ["--model", model]
    argv += section_argv(cfg, "policy")
    argv += section_argv(cfg, "physics")
    argv += section_argv(cfg, "render")
    argv += section_argv(cfg, "nyx")
    argv += section_argv(cfg, "recording")
    argv += section_argv(cfg, "sysid")
    if get_path(cfg, "sysid.profile_json") is None:
        default_profile = ra_paths.sysid_profile_json(assets_root)
        if os.path.isfile(default_profile):
            argv += ["--sysid-profile-json", default_profile]
    argv += section_argv(cfg, "scoring")

    episodes = get_path(cfg, "run.episodes")
    if episodes is not None:
        argv += ["--episodes", str(int(episodes))]
    max_steps = get_path(cfg, "run.max_steps")
    if max_steps is not None:
        argv += ["--max_steps", str(int(max_steps))]

    for extra in (get_path(cfg, "policy.extra_args") or []) + (get_path(cfg, "extra_args") or []):
        argv += str(extra).split() if isinstance(extra, str) and " " in extra else [str(extra)]

    argv += ["--rec_dir", rec_dir]
    return argv


def dedupe_last_wins(argv: list[str]) -> list[str]:
    """Collapse repeated ``--flag value`` pairs, keeping the last occurrence (argparse semantics).

    Used only for comparing against the historical shell launchers, which emitted a few
    flags several times.
    """
    pairs: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        values: list[str] = []
        j = i + 1
        while j < len(argv) and not argv[j].startswith("--"):
            values.append(argv[j])
            j += 1
        pairs.append((token, values))
        i = j
    seen: dict[str, int] = {}
    for idx, (flag, _values) in enumerate(pairs):
        seen[flag] = idx
    kept = [pairs[idx] for idx in sorted(seen.values())]
    out: list[str] = []
    for flag, values in kept:
        out.append(flag)
        out += values
    return out


def run_output_dir(cfg: Mapping) -> str:
    root = os.path.abspath(os.path.expanduser(str(get_path(cfg, "run.output_root", "./results"))))
    return os.path.join(root, str(get_path(cfg, "run.name", "run")), str(get_path(cfg, "policy.name")))


def dump_yaml(cfg: Mapping) -> str:
    return yaml.safe_dump(dict(cfg), sort_keys=False, default_flow_style=False)
