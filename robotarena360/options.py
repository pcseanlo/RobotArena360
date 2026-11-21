"""Evaluator-local Eden option adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING

from genesis.typing import Vec3FType

from eden.options.entities import EntityOptions, PlaneOptions, SceneOptions
from eden.options.envs import EnvOptions
from eden.options.splat import SplatOptions


class EvaluationEnvOptions(EnvOptions):
    """Allow evaluator-only Genesis scene overrides through Eden's existing hook."""

    model_config = {**EnvOptions.model_config, "extra": "allow"}


# The two scene options below come from the lab's Eden ``robotarena360`` branch
# (``eden/options/scenes/worldlabs/custom.py``); public Eden does not ship them, and nothing else uses them.


class CustomSplatOptions(SplatOptions):
    """Splat options for a custom scene; pass the scene splat as ``background=PCDOptions(...)``
    (:class:`~eden.options.splat.PCDOptions`).

    Like every :class:`SplatOptions`, PCDs are extras collected into ``pcds`` (read the splat as
    ``pcds["background"]``). A declared ``background`` field would stay out of ``pcds``, so the env
    would render no splat.
    """

    sh_degree: int = 0
    bg_color: Vec3FType = (0.5, 0.5, 0.5)
    znear: float = 0.05
    zfar: float = 10.0
    scale_modifier: float = 1.0


class CustomSceneOptions(SceneOptions):
    """A scene of a ground plane (support sampling off unless asked for) plus an optional ``background`` entity."""

    if TYPE_CHECKING:
        plane: PlaneOptions

    background: EntityOptions | None = None

    def __init__(self, is_support_enabled: bool = False, **data):
        if "plane" not in data:
            data["plane"] = PlaneOptions(is_support_enabled=is_support_enabled)
        super().__init__(**data)
