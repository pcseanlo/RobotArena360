"""Record what a run was made with: code commits, simulator versions, config, scene files.

``ra360 run`` writes one ``run_manifest_<stamp>.json`` per invocation into the run folder and
updates it after every scene. ``ra360 submit`` reads it: scores are only comparable between runs
on the same simulator, and the npz files alone cannot say which one produced them.

Collecting never fails a run: anything that cannot be determined is recorded as ``None``.
"""

from __future__ import annotations

import datetime as _dt
import glob
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
from collections.abc import Mapping

from robotarena360 import config as ra_config
from robotarena360 import paths as ra_paths

MANIFEST_FORMAT = 1
MANIFEST_GLOB = "run_manifest_*.json"
PACKAGES = ("eden-world", "genesis-world", "gs-nyx", "gs-nyx-plugin", "torch", "numpy")


def now() -> str:
    """Local wall-clock time, the clock the evaluator stamps its episode folders with."""
    return _dt.datetime.now().isoformat(timespec="seconds")


def _output(cmd: list[str]) -> str | None:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def git_state(path: str) -> dict:
    """Commit of the checkout that tracks ``path``, and the tracked files changed since.

    ``commit`` is None when ``path`` is not tracked by the repository around it, e.g. a package
    copied into the site-packages of a venv that happens to live inside another checkout.
    """
    folder = os.path.dirname(os.path.abspath(path))
    git = ["git", "-C", folder]
    if _output([*git, "ls-files", "--error-unmatch", os.path.basename(path)]) is None:
        return {"commit": None, "changed_files": None}
    changed = _output([*git, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all"])
    return {
        "commit": _output([*git, "rev-parse", "HEAD"]),
        "changed_files": None if changed is None else [line.split(maxsplit=1)[1] for line in changed.splitlines()],
    }


def changed_since(path: str, commit: str) -> list[str] | None:
    """Tracked files that differ from ``commit`` in the checkout around ``path``, committed or not.

    None when the checkout does not contain that commit.
    """
    changed = _output(["git", "-C", os.path.dirname(os.path.abspath(path)),
                       "diff", "--name-only", "--ignore-submodules=all", commit])
    return None if changed is None else changed.splitlines()


def in_history(commit: str) -> bool:
    """Is ``commit`` part of this RobotArena360 checkout's history?"""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return False
    return _output(["git", "-C", os.path.dirname(os.path.abspath(ra_paths.__file__)),
                    "merge-base", "--is-ancestor", commit, "HEAD"]) is not None


def leaderboard() -> dict:
    """The simulator and scene files of the current leaderboard version."""
    return ra_config.load_yaml(os.path.join(ra_config.CONFIGS_DIR, "leaderboard.yaml"))


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _eden_init() -> str | None:
    """Path of the ``eden`` package this interpreter would import, without importing it."""
    try:
        spec = importlib.util.find_spec("eden")
    except (ImportError, ValueError):
        return None
    return spec.origin if spec else None


def collect_versions() -> dict:
    eden_init = _eden_init()
    eden = {"commit": None, "changed_files": None}
    if eden_init:
        eden = git_state(eden_init)
        if eden["commit"]:
            eden["changed_since_leaderboard"] = changed_since(eden_init, leaderboard()["eden_commit"])
    gpus = _output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    return {
        "robotarena360": git_state(ra_paths.__file__),
        "eden": eden,
        "packages": {name: _package_version(name) for name in PACKAGES},
        "python": platform.python_version(),
        "gpus": gpus.splitlines() if gpus else [],
    }


def scene_fingerprint(assets_root: str, scene: str, splat_name: str = "gaussian_trimmed.ply") -> str:
    """One sha256 over the scene files that set its geometry, layout, look and scoring."""
    root = ra_paths.ScenePaths(assets_root, scene).scene_root
    files = {os.path.join(root, rel) for rel in ra_paths.REQUIRED_SCENE_FILES}
    files.add(os.path.join(root, ra_paths.BACKGROUND_DIR, splat_name))
    files.update(glob.glob(os.path.join(root, ra_paths.METADATA_DIR, "masks", "*.json")))
    files.update(glob.glob(os.path.join(root, ra_paths.METADATA_DIR, "physical_properties.json")))
    files.update(glob.glob(os.path.join(root, ra_paths.OBJECTS_DIR, "*.glb")))
    total = hashlib.sha256()
    for path in sorted(files):
        if os.path.isfile(path):
            with open(path, "rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            total.update(f"{os.path.relpath(path, root)} {digest}\n".encode())
    return total.hexdigest()


class RunManifest:
    """The manifest of one ``ra360 run`` invocation, rewritten as its scenes start and finish."""

    def __init__(self, rec_dir: str, stamp: str, cfg: Mapping, scenes: list[str]):
        self.data = {
            "format": MANIFEST_FORMAT,
            "started": now(),
            "versions": collect_versions(),
            "config": dict(cfg),
            "scenes": {scene: {"started": None, "finished": None, "exit_code": None, "assets": None}
                       for scene in scenes},
        }
        self.path = self._claim(rec_dir, stamp)
        self._write()

    @staticmethod
    def _claim(rec_dir: str, stamp: str) -> str:
        """A file name no other job owns: the parts of a split run may start in the same second."""
        suffix = 1
        while True:
            name = f"run_manifest_{stamp}.json" if suffix == 1 else f"run_manifest_{stamp}_{suffix}.json"
            path = os.path.join(rec_dir, name)
            try:
                with open(path, "x", encoding="utf-8"):
                    return path
            except FileExistsError:
                suffix += 1

    def _write(self) -> None:
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.data, handle, indent=2)
        os.replace(tmp, self.path)

    def scene_started(self, scene: str, assets_root: str, splat_name: str) -> None:
        self.data["scenes"][scene].update(
            started=now(), assets=scene_fingerprint(assets_root, scene, splat_name))
        self._write()

    def scene_finished(self, scene: str, exit_code: int) -> None:
        self.data["scenes"][scene].update(finished=now(), exit_code=exit_code)
        self._write()
