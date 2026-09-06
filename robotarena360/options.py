"""Evaluator-local Eden option adapters."""

from eden.options.envs import EnvOptions


class EvaluationEnvOptions(EnvOptions):
    """Allow evaluator-only Genesis scene overrides through Eden's existing hook."""

    model_config = {**EnvOptions.model_config, "extra": "allow"}
