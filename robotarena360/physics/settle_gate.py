"""Settle gate for asynchronous (plant-paced) policy action execution.

Used by robotarena360/evaluator.py when ``--settle-gate`` is set: a due
policy action is consumed only once the arm has tracked the currently applied
joint-position target (max per-joint error below ``threshold_rad``) or the
action has waited ``max_wait_steps`` control ticks (fail-open timeout, so
unreachable targets - contact, joint limits - never stall an episode).

Pure numpy; no simulator dependency so it can be unit-tested anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SettleGate:
    threshold_rad: float = 0.02
    max_wait_steps: int = 25
    wait_steps: int = 0
    total_wait_steps: int = 0
    timeouts: int = 0
    last_error_rad: float = float("nan")
    _warned: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if self.threshold_rad <= 0.0:
            raise ValueError("threshold_rad must be positive")
        if self.max_wait_steps < 0:
            raise ValueError("max_wait_steps must be >= 0")

    def ready(self, qpos: np.ndarray | None, target: np.ndarray | None) -> bool:
        """True when the next action may be consumed."""
        if target is None or qpos is None:
            # First action of the episode: nothing to settle to yet.
            self.last_error_rad = float("nan")
            return True
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
        if target.shape != qpos.shape or not np.all(np.isfinite(target)):
            if not self._warned:
                print(
                    "  [settle-gate] non-finite or mismatched arm target "
                    f"(target {target.shape}, qpos {qpos.shape}); failing open"
                )
                self._warned = True
            self.last_error_rad = float("nan")
            return True
        self.last_error_rad = float(np.max(np.abs(target - qpos)))
        if self.last_error_rad < self.threshold_rad:
            return True
        if self.wait_steps >= self.max_wait_steps:
            self.timeouts += 1
            return True
        return False

    def note_wait(self) -> None:
        self.wait_steps += 1
        self.total_wait_steps += 1

    def note_consume(self) -> int:
        """Return how many ticks the consumed action waited and reset the counter."""
        waited, self.wait_steps = self.wait_steps, 0
        return waited
