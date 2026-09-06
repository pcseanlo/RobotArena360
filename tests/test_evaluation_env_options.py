import genesis as gs

from robotarena360.options import EvaluationEnvOptions


def test_vis_options_are_kept_as_evaluator_scene_override():
    vis_options = gs.options.VisOptions(ambient_light=(0.2, 0.3, 0.4))
    options = EvaluationEnvOptions(vis_options=vis_options)

    assert options.__pydantic_extra__["vis_options"] is vis_options
