"""Success conditions and staged scoring for RobotArena360 rollouts.

Vendored from the lab's ``manip-eureka-droid/v2`` evalkit; the rubric modules
(``spec``, ``primitives``, ``archetypes``, ``curves``, ``geom``) are unchanged, only the
data-location layer (``paths``, ``loader``, ``scene``, ``registry``) was rewired to the asset
release layout. See ``docs/SCORING_SPEC.md`` for the data contract and semantics.

Contract, in four calls::

    episode = Episode.from_npz(path)              # or Episode.from_arrays(...) in-process
    task    = load_task(episode.id.scene)
    meta    = load_scene(episode.id.scene, episode.n_objects)
    result  = evaluate(task, episode, meta)

:func:`score_episode` bundles them.
"""

from __future__ import annotations

from os import PathLike

from .loader import Episode, EpisodeId, find_episodes, list_scenes, load_scene_episodes
from .registry import TaskNotFound, available_tasks, has_task, load_task
from .scene import SceneMeta, SceneMetaError, load_scene
from .spec import SUCCESS_HOLD_STEPS, SUCCESS_TAU, Result, evaluate


def score_episode(episode: "Episode | str | PathLike", *, assets_root: str | None = None) -> Result:
    """Score one rollout: load its task spec and scene metadata, then evaluate.

    Raises :class:`TaskNotFound` when no spec exists for the scene and
    :class:`SceneMetaError` when the scene metadata cannot be bound to the npz objects.
    """
    if not isinstance(episode, Episode):
        episode = Episode.from_npz(episode)
    task = load_task(episode.id.scene)
    meta = load_scene(episode.id.scene, episode.n_objects, root=assets_root)
    return evaluate(task, episode, meta)


def result_record(result: Result, *, instruction: str | None = None, rubric_tag: str = "v2") -> dict:
    """JSON-serialisable summary of a :class:`Result` (written as ``<stem>_score.json``)."""
    return {
        "scene": result.scene,
        "policy": result.policy,
        "run": result.episode,
        "success": bool(result.success),
        "success_step": result.success_step,
        "score": round(float(result.trajectory_score), 6),
        "peak_score": round(float(result.peak_score), 6),
        "final_score": round(float(result.final_score), 6),
        "cleanliness": round(float(result.cleanliness), 6),
        "proxy_success": bool(result.proxy_success),
        "variant": result.variant,
        "stage_peaks": {k: round(float(v), 6) for k, v in result.stage_peaks.items()},
        "stage_first_reached": {k: (None if v is None else int(v)) for k, v in result.stage_first_reached.items()},
        "instruction": instruction,
        "rubric": {
            "tag": rubric_tag,
            "success_tau": SUCCESS_TAU,
            "success_hold_steps": SUCCESS_HOLD_STEPS,
        },
    }


__all__ = [
    "Episode", "EpisodeId", "Result", "SceneMeta", "SceneMetaError", "TaskNotFound",
    "available_tasks", "evaluate", "find_episodes", "has_task", "list_scenes", "load_scene",
    "load_scene_episodes", "load_task", "result_record", "score_episode",
]
