"""Discovery of per-scene task specs in :mod:`robotarena360.task_specs`."""

from __future__ import annotations

import importlib
from functools import lru_cache

from .paths import TASKS_DIR
from .spec import AnyTask, TaskGroup, TaskSpec

TASKS_PACKAGE = "robotarena360.task_specs"


class TaskNotFound(RuntimeError):
    pass


@lru_cache(maxsize=None)
def load_task(scene: str) -> AnyTask:
    """Import ``robotarena360.task_specs.<scene>`` and return its ``TASK``.

    Cached per scene: a task spec is immutable data and the evaluator scores one scene per
    process, so the cache never grows beyond the benchmark scene count.
    """
    path = TASKS_DIR / f"{scene}.py"
    if not path.exists():
        raise TaskNotFound(f"no task spec for scene {scene!r} (expected {path})")
    try:
        module = importlib.import_module(f"{TASKS_PACKAGE}.{scene}")
    except ImportError as exc:
        raise TaskNotFound(f"cannot import task spec for {scene!r}: {exc}") from exc
    task = getattr(module, "TASK", None)
    if not isinstance(task, (TaskSpec, TaskGroup)):
        raise TaskNotFound(f"{path} does not define a TaskSpec or TaskGroup named TASK")
    if task.scene != scene:
        raise TaskNotFound(f"{path} declares scene {task.scene!r}, expected {scene!r}")
    return task


def available_tasks() -> list[str]:
    if not TASKS_DIR.exists():
        return []
    return sorted(p.stem for p in TASKS_DIR.glob("*.py") if not p.stem.startswith("_"))


def has_task(scene: str) -> bool:
    return (TASKS_DIR / f"{scene}.py").exists()
