"""Reporting helpers for system identification (tables, plots, summary)."""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from eden.extensions.sysid.parameter import ParameterSet
from eden.extensions.sysid.trajectory import Trajectory

if TYPE_CHECKING:
    from eden.extensions.sysid.base import FitResult


def parameter_table(
    initial: ParameterSet,
    identified: ParameterSet,
    digits: int = 4,
) -> str:
    """Human-readable comparison of initial vs identified parameters."""
    lines = [f"{'name':<32}{'initial':>14}{'identified':>14}{'rel Δ':>10}"]
    for p in identified:
        init = initial[p.name].value
        for i in range(p.size):
            label = p.name if p.size == 1 else f"{p.name}[{i}]"
            v0, v1 = float(init.ravel()[i]), float(p.value.ravel()[i])
            rel = (v1 - v0) / v0 if abs(v0) > 1e-12 else float("nan")
            lines.append(f"{label:<32}{v0:>14.{digits}g}{v1:>14.{digits}g}{rel * 100:>9.1f}%")
    return "\n".join(lines)


def parameter_labels(parameters: ParameterSet) -> list[str]:
    """Return labels in the same order as ``ParameterSet.as_vector``."""
    labels: list[str] = []
    for parameter in parameters:
        if parameter.frozen:
            continue
        if parameter.size == 1:
            labels.append(parameter.name)
        else:
            labels.extend(
                f"{parameter.name}[{index}]" for index in range(parameter.size)
            )
    return labels


def jacobian_diagnostics(
    jacobian: np.ndarray | None,
    *,
    cost: float,
    labels: Sequence[str],
) -> dict[str, Any]:
    """Summarize local parameter identifiability from a least-squares Jacobian.

    The SciPy backend differentiates with respect to unit-scaled parameters, so
    column norms and singular values are comparable even when physical Kp and Kd
    bounds have very different magnitudes.  Standard errors are local,
    linearized estimates and should be treated as diagnostics rather than formal
    confidence intervals when model mismatch dominates measurement noise.
    """
    if jacobian is None:
        return {
            "available": False,
            "parameter_labels": list(labels),
            "reason": "optimizer did not return a Jacobian",
        }

    matrix = np.asarray(jacobian, dtype=np.float64)
    if matrix.ndim != 2:
        return {
            "available": False,
            "parameter_labels": list(labels),
            "reason": f"expected a 2-D Jacobian, got shape {matrix.shape}",
        }
    rows, columns = matrix.shape
    finite = bool(np.all(np.isfinite(matrix)))
    if not finite or columns == 0:
        return {
            "available": True,
            "finite": finite,
            "shape": [rows, columns],
            "parameter_labels": list(labels),
            "full_column_rank": False,
            "rank": 0,
            "condition_number": float("inf"),
        }

    singular_values = np.linalg.svd(matrix, compute_uv=False)
    gram = matrix.T @ matrix
    largest = float(singular_values[0]) if singular_values.size else 0.0
    tolerance = np.finfo(np.float64).eps * max(rows, columns) * largest
    rank = int(np.count_nonzero(singular_values > tolerance))
    smallest = float(singular_values[-1]) if singular_values.size else 0.0
    condition = (
        largest / smallest
        if rank == columns and smallest > 0.0
        else float("inf")
    )
    column_norms = np.linalg.norm(matrix, axis=0)

    residual_dof = max(rows - rank, 1)
    residual_variance = max(2.0 * float(cost), 0.0) / residual_dof
    covariance = np.linalg.pinv(gram, rcond=1e-12) * residual_variance
    standard_error = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    safe_denominator = np.outer(standard_error, standard_error)
    correlation = np.divide(
        covariance,
        safe_denominator,
        out=np.zeros_like(covariance),
        where=safe_denominator > 0.0,
    )
    np.fill_diagonal(correlation, 0.0)

    normalized_labels = list(labels)
    if len(normalized_labels) != columns:
        normalized_labels = [f"parameter[{index}]" for index in range(columns)]
    weakest_index = int(np.argmin(column_norms))
    strongest_correlation = (
        float(np.max(np.abs(correlation))) if columns > 1 else 0.0
    )
    return {
        "available": True,
        "finite": finite,
        "shape": [rows, columns],
        "parameter_labels": normalized_labels,
        "rank": rank,
        "full_column_rank": rank == columns,
        "condition_number": float(condition),
        "singular_values": singular_values.tolist(),
        "column_norms": column_norms.tolist(),
        "weakest_parameter": normalized_labels[weakest_index],
        "weakest_column_norm": float(column_norms[weakest_index]),
        "linearized_standard_error_unit": standard_error.tolist(),
        "max_absolute_parameter_correlation": strongest_correlation,
        "rank_tolerance": float(tolerance),
    }


def trajectory_excitation_diagnostics(
    trajectories: Sequence[Trajectory],
    *,
    n_dofs: int | None = None,
) -> dict[str, Any]:
    """Measure whether recorded commands excite proportional and derivative terms."""
    target_errors: list[np.ndarray] = []
    velocities: list[np.ndarray] = []
    for trajectory in trajectories:
        if (
            trajectory.action is None
            or trajectory.dofs_pos is None
            or len(trajectory) == 0
        ):
            continue
        width = min(trajectory.action.shape[1], trajectory.dofs_pos.shape[1])
        if n_dofs is not None:
            width = min(width, n_dofs)
        if width == 0:
            continue
        initial_qpos = trajectory.initial_state.get("qpos")
        if initial_qpos is None:
            continue
        previous_position = np.concatenate(
            (
                np.asarray(initial_qpos, dtype=np.float64)[:width][None, :],
                trajectory.dofs_pos[:-1, :width],
            ),
            axis=0,
        )
        target_errors.append(
            trajectory.action[:, :width] - previous_position[: len(trajectory)]
        )
        dt = float(trajectory.dt)
        if dt > 0.0:
            velocities.append(
                (trajectory.dofs_pos[:, :width] - previous_position[: len(trajectory)])
                / dt
            )

    if not target_errors or not velocities:
        return {"available": False, "reason": "position/action data are incomplete"}
    error = np.concatenate(target_errors, axis=0)
    velocity = np.concatenate(velocities, axis=0)

    def _rms(values: np.ndarray) -> list[float]:
        return np.sqrt(np.mean(values * values, axis=0)).tolist()

    return {
        "available": True,
        "sample_count": int(error.shape[0]),
        "target_error_rms_rad": _rms(error),
        "target_error_p90_abs_rad": np.quantile(
            np.abs(error), 0.9, axis=0
        ).tolist(),
        "velocity_rms_rad_s": _rms(velocity),
        "velocity_p90_abs_rad_s": np.quantile(
            np.abs(velocity), 0.9, axis=0
        ).tolist(),
    }


def signal_plots(
    predicted: Mapping[str, np.ndarray] | Mapping[str, Mapping[str, np.ndarray]],
    measured: Trajectory,
    signals: Sequence[str],
    save_dir: str | pathlib.Path,
    dof_names: Sequence[str] | None = None,
) -> list[pathlib.Path]:
    """Write per-signal matplotlib plots comparing one or more predictions against measurement.

    ``predicted`` accepts two forms:
    - **Single trace**: ``{signal_name: array(n_steps, dim)}`` — one
      dashed "predicted" line is plotted alongside the measurement.
    - **Multiple named traces**: ``{label: {signal_name: array(...)}}``
      — each label is drawn with its own line style, e.g.
      ``{"initial": pred0, "identified": pred1}`` to visualise the
      pre- vs post-optimisation fit on the same axes.

    Each signal gets one figure with one subplot per DOF column. Requires
    matplotlib; returns the list of written file paths.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("signal_plots requires matplotlib.") from exc

    save_dir = pathlib.Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    times = measured.times
    dof_names = tuple(dof_names) if dof_names is not None else measured.dof_names

    # Normalise predicted -> dict[label, dict[signal, array]].
    first_value = next(iter(predicted.values())) if predicted else None
    is_multi = isinstance(first_value, Mapping)
    if is_multi:
        traces: dict[str, Mapping[str, np.ndarray]] = dict(predicted)  # type: ignore[assignment]
    else:
        traces = {"predicted": predicted}  # type: ignore[dict-item]

    # Measurement = dotted reference. Predictions = continuous; semantically
    # meaningful labels get fixed colors so pre/post-fit are instantly
    # readable across runs. Unknown labels fall back to the default cycle.
    label_colors: dict[str, str] = {
        "initial": "lightblue",
        "baseline": "lightblue",
        "identified": "red",
    }
    written: list[pathlib.Path] = []

    for signal in signals:
        meas = measured.signal(signal)
        signal_traces = [(label, pred.get(signal)) for label, pred in traces.items()]
        signal_traces = [(label, arr) for label, arr in signal_traces if arr is not None]
        if meas is None or not signal_traces:
            continue
        n = min(min(arr.shape[0] for _, arr in signal_traces), meas.shape[0])
        dim = signal_traces[0][1].shape[-1]

        fig, axes = plt.subplots(dim, 1, figsize=(10, 1.2 * max(dim, 2)), sharex=True)
        if dim == 1:
            axes = [axes]
        for j in range(dim):
            axes[j].plot(
                times[:n],
                meas[:n, j],
                label="measured",
                linewidth=1.0,
                linestyle=":",
                color="black",
            )
            for label, pred in signal_traces:
                axes[j].plot(
                    times[:n],
                    pred[:n, j],
                    label=label,
                    linewidth=1.0,
                    linestyle="-",
                    color=label_colors.get(label),
                )
            title = dof_names[j] if dof_names and j < len(dof_names) else f"{signal}[{j}]"
            axes[j].set_ylabel(title, fontsize=8)
        axes[0].legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("time [s]")
        fig.suptitle(signal)
        fig.tight_layout()
        out = save_dir / f"{signal}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        written.append(out)
    return written


def write_summary(
    save_dir: str | pathlib.Path,
    initial: ParameterSet,
    identified: ParameterSet,
    result: "FitResult",
) -> None:
    """Write identified parameters as YAML plus a human-readable summary.txt."""
    save_dir = pathlib.Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    identified.save_yaml(save_dir / "params_identified.yaml")
    initial.save_yaml(save_dir / "params_initial.yaml")

    table = parameter_table(initial, identified)
    header = f"cost={result.cost:.6g} nfev={result.nfev} {result.message}".strip()
    (save_dir / "summary.txt").write_text(f"{header}\n\n{table}\n")
