"""Measured and predictive pressure with a causal, lane-level reliability gate."""
from collections import deque
from dataclasses import dataclass

import numpy as np

RULES = ("fixed_time", "max_pressure", "predictive_pressure", "guarded_pressure", "gated_pressure")


@dataclass(frozen=True)
class Movement:
    incoming: int
    outgoing: int | None
    turn_share: float


class ReliabilityGate:
    def __init__(self, size, horizon_steps, eligible, weight=0.5):
        self.size = size
        self.horizon = horizon_steps
        self.eligible = np.asarray(eligible, dtype=bool)
        self.weight = weight
        self.pending = {}
        self.errors = deque(maxlen=12)

    def update(self, step, measured, prediction):
        """Score only old forecasts whose targets are now observable."""
        matured = self.pending.pop(step, None)
        if matured is not None:
            forecast, persistence = matured
            self.errors.append((np.abs(forecast - measured), np.abs(persistence - measured)))
        if prediction is None or not np.isfinite(prediction).all():
            self.pending.clear()
            self.errors.clear()
            return np.zeros(self.size), "forecast unavailable"
        self.pending[step + self.horizon] = (prediction.copy(), measured.copy())
        if len(self.errors) < 3:
            return np.zeros(self.size), "collecting forecast errors"
        error = np.mean(self.errors, axis=0)
        trusted = self.eligible & (error[0] < 0.95 * error[1])
        return self.weight * trusted, "forecast blended" if trusted.any() else "measured fallback"


def phase_pressures(phases, queues, occupied, guard):
    scores, blocked = [], []
    for movements in phases:
        full = [
            link for link in movements
            if link.outgoing is not None and occupied[link.outgoing] >= 0.85
        ]
        scores.append(sum(
            link.turn_share * (queues[link.incoming] - (0 if link.outgoing is None else queues[link.outgoing]))
            for link in movements
        ))
        blocked.append(bool(full) if guard else False)
    return np.asarray(scores), blocked


def choose_phase(scores, blocked, phase, age, min_green=8, max_green=45):
    """Within phase constraints, retain the current phase on a pressure tie."""
    if age < min_green:
        return phase, "minimum green"
    forced = age >= max_green
    candidates = [i for i in range(len(scores)) if not blocked[i] and (i != phase or not forced)]
    if not candidates:
        return ((phase + 1) % len(scores), "maximum green override") if forced else (phase, "downstream full")
    best = max(candidates, key=lambda i: (scores[i], i == phase))
    return best, "maximum green" if forced else ("pressure switch" if best != phase else "pressure hold")
