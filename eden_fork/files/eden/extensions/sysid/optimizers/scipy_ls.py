"""SciPy least-squares optimizer for system identification."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares

from eden.extensions.sysid.base import SYSID_REGISTRY, FitResult, SystemIdentificationBase
from eden.extensions.sysid.parameter import ParameterSet
from eden.extensions.sysid.residual import multi_trajectory_residual
from eden.extensions.sysid.rollout import batched_candidate_trajectory_rollout
from eden.extensions.sysid.trajectory import Trajectory


@SYSID_REGISTRY.register()
class SciPyLeastSquares(SystemIdentificationBase):
    """Trust-Region Reflective least-squares with box bounds.

    Operates on a unit-hypercube reparameterisation of the free parameters
    — decision variables live in ``[0, 1]`` regardless of their physical
    scale — so the finite-difference Jacobian uses a step of ``diff_step``
    fraction of each parameter's bound range (not ``sqrt(eps)`` of its
    absolute value, which is below the sim's numerical floor for most
    solver fields). This is the same reparameterisation the CMA-ES backend
    uses.

    Extra options
    -------------
    diff_step: float
        Relative FD step in unit space. ``1e-2`` = 1 % of each bound
        range. Too small → FD underflows to numerical noise and the
        optimiser terminates at ``xtol`` with no progress; too large →
        the Jacobian becomes a secant rather than a derivative.
    parallel_fd: bool
        If True, evaluate an ``(n_params + 1) × trajectory_batch_size`` grid
        on the GPU. The center residual and all FD columns come from the same
        bundle and are cached across SciPy's separate ``fun``/``jac`` calls.
        Falls back to scipy's default serial 2-point FD when False.
    """

    diff_step: float = 1e-2
    parallel_fd: bool = False

    def fit(
        self,
        params: ParameterSet,
        trajectories: Sequence[Trajectory],
    ) -> tuple[ParameterSet, FitResult]:
        opt_params = params.copy()
        n = opt_params.size
        if n == 0:
            return opt_params, FitResult(cost=0.0, nfev=0, x=np.zeros(0), message="no free parameters")

        lo, hi = opt_params.get_bounds()
        span = np.where(hi > lo, hi - lo, 1.0)
        x0 = opt_params.as_vector()
        x0_unit = np.clip((x0 - lo) / span, 0.0, 1.0)

        def _to_physical(x_unit: np.ndarray) -> np.ndarray:
            return lo + np.clip(x_unit, 0.0, 1.0) * span

        jac_arg = "2-point"
        K = n + 1  # center + one perturbation per parameter
        cache_x: np.ndarray | None = None
        cache_residual: np.ndarray | None = None
        cache_jacobian: np.ndarray | None = None
        bundle_evaluations = 0
        cost_history: list[float] = []

        def evaluate_parallel_bundle(x_unit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nonlocal cache_x, cache_residual, cache_jacobian, bundle_evaluations
            if cache_x is not None and np.array_equal(cache_x, x_unit):
                assert cache_residual is not None and cache_jacobian is not None
                return cache_residual, cache_jacobian
            started = time.perf_counter()
            cache_residual, cache_jacobian = self._parallel_residual_and_jacobian(
                opt_params, trajectories, lo, span, K, x_unit
            )
            cache_x = np.array(x_unit, copy=True)
            bundle_evaluations += 1
            cost_history.append(0.5 * float(cache_residual @ cache_residual))
            if self.verbose:
                print(
                    f"[sysid] full-data GPU bundle {bundle_evaluations} finished in "
                    f"{time.perf_counter() - started:.1f}s "
                    f"({len(trajectories)} trajectories, batch={self.trajectory_batch_size}).",
                    flush=True,
                )
            return cache_residual, cache_jacobian

        def residual_fn(x_unit: np.ndarray) -> np.ndarray:
            if self.parallel_fd:
                residual, _ = evaluate_parallel_bundle(x_unit)
                return residual
            opt_params.update_from_vector(_to_physical(x_unit))
            return self.evaluate(opt_params, trajectories)

        if self.parallel_fd:
            if self.trajectory_batch_size < 1:
                raise ValueError("trajectory_batch_size must be positive.")
            required_envs = K * self.trajectory_batch_size
            if self._env.num_envs != required_envs:
                raise ValueError(
                    "SciPyLeastSquares(parallel_fd=True) requires "
                    "env.num_envs == (n_params + 1) * trajectory_batch_size "
                    f"(got {self._env.num_envs}, expected {required_envs})."
                )

            def jac_fn(x_unit: np.ndarray) -> np.ndarray:
                _, jacobian = evaluate_parallel_bundle(x_unit)
                return jacobian

            jac_arg = jac_fn

        result = least_squares(
            residual_fn,
            x0_unit,
            bounds=(np.zeros(n), np.ones(n)),
            max_nfev=self.max_iters,
            verbose=2 if self.verbose else 0,
            x_scale=1.0,
            diff_step=self.diff_step,
            jac=jac_arg,
        )

        x_star = _to_physical(result.x)
        opt_params.update_from_vector(x_star)

        return opt_params, FitResult(
            cost=float(result.cost),
            nfev=int(result.nfev),
            x=x_star,
            jacobian=getattr(result, "jac", None),
            message=str(result.message),
            history=np.asarray(cost_history, dtype=np.float64),
            extras={
                "optimality": float(result.optimality),
                "status": int(result.status),
                "x_unit": np.asarray(result.x),
            },
        )

    def _parallel_residual_and_jacobian(
        self,
        opt_params: ParameterSet,
        trajectories: Sequence[Trajectory],
        lo: np.ndarray,
        span: np.ndarray,
        K: int,
        x_unit: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the residual and forward-difference Jacobian in one GPU pass."""
        n = opt_params.size
        h = float(self.diff_step)
        unit_candidates = np.tile(x_unit, (K, 1))
        for i in range(n):
            xp = x_unit[i] + h
            unit_candidates[i + 1, i] = x_unit[i] - h if xp > 1.0 else xp
        candidates = lo + np.clip(unit_candidates, 0.0, 1.0) * span

        batch_size = self.trajectory_batch_size
        per_candidate_blocks: list[list[np.ndarray | None]] = [
            [None] * len(trajectories) for _ in range(K)
        ]
        weights = self.trajectory_weights or [1.0] * len(trajectories)
        # Group similar lengths so short trajectories do not spend most of
        # their time padding behind one long episode. Residual blocks are put
        # back in original order below, preserving exact serial semantics.
        ordered_indices = sorted(range(len(trajectories)), key=lambda i: len(trajectories[i]))
        for batch_start in range(0, len(ordered_indices), batch_size):
            batch_indices = ordered_indices[batch_start : batch_start + batch_size]
            real_batch = [trajectories[index] for index in batch_indices]
            real_count = len(real_batch)
            padded_batch = real_batch + [real_batch[-1]] * (batch_size - real_count)
            predictions = batched_candidate_trajectory_rollout(
                self._env,
                opt_params,
                candidates,
                padded_batch,
                entity_name=self.entity_name,
                signals=self.signals,
            )
            for batch_index, (trajectory_index, trajectory) in enumerate(
                zip(batch_indices, real_batch)
            ):
                for k in range(K):
                    pred_k = {
                        name: values[k, batch_index, : len(trajectory)]
                        for name, values in predictions.items()
                    }
                    r = multi_trajectory_residual(
                        [pred_k],
                        [trajectory],
                        signals=self.signals,
                        weights=self.signal_weights,
                        scales=self.signal_scales,
                        trajectory_weights=[weights[trajectory_index]],
                        normalize=self.normalize,
                    )
                    per_candidate_blocks[k][trajectory_index] = r

        if any(block is None for blocks in per_candidate_blocks for block in blocks):
            raise RuntimeError("Internal error: missing trajectory residual block.")
        per_candidate_residuals = [
            np.concatenate(blocks)  # type: ignore[arg-type]
            for blocks in per_candidate_blocks
        ]
        center = per_candidate_residuals[0]
        jacobian = np.empty((center.size, n), dtype=np.float64)
        for i in range(n):
            step_sign = 1.0 if (x_unit[i] + h) <= 1.0 else -1.0
            jacobian[:, i] = (
                per_candidate_residuals[i + 1] - center
            ) / (step_sign * h)
        return center, jacobian
