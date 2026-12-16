"""Policy decisions and telemetry for the study and the dashboard."""
from collections import deque
import time

import numpy as np

from .pressure import RULES, ReliabilityGate, choose_phase, phase_pressures
from .scenarios import DECISION


class LiveController:
    def __init__(self, sim, controller, predictor=None, actor=None):
        self.sim = sim
        self.controller = controller
        self.predictor = predictor
        self.actor = actor
        self.history = deque(maxlen=6)
        size = len(sim.lanes)
        eligible = predictor.eligible if predictor else np.zeros(size, dtype=bool)
        self.gate = ReliabilityGate(size, horizon_steps=2, eligible=eligible)
        self.index = 0

    def decide(self, features):
        begin = time.perf_counter()
        self.history.append(features)
        measured = features[:, 0]
        prediction = None
        if self.predictor and len(self.history) == self.history.maxlen:
            prediction = self.predictor(np.stack(self.history, axis=1))
        weights, gate_status = self.gate.update(self.index, measured, prediction)
        score_queues = measured
        if prediction is not None and self.controller in ("predictive_pressure", "guarded_pressure", "gated_pressure"):
            blend = weights if self.controller == "gated_pressure" else 0.5
            score_queues = measured + blend * (prediction - measured)

        targets, junction_frames = {}, []
        actor_targets = self.actor.targets(self.sim, features) if self.actor is not None else {}
        if self.controller not in RULES and not actor_targets:
            raise ValueError(f"Controller {self.controller} has no loaded checkpoint")
        for junction, signal in self.sim.signals.items():
            phase = signal.phase
            phase_targets = self.sim.phases[junction]
            guard = self.controller in ("gated_pressure", "guarded_pressure")
            scores, blocked = phase_pressures(phase_targets, score_queues, features[:, 1], guard)
            plain_scores, _ = phase_pressures(phase_targets, measured, features[:, 1], False)
            counterfactual, _ = choose_phase(plain_scores, [False] * len(blocked), phase, signal.age)
            if signal.stage != "green":
                target, reason = phase, signal.stage
            elif self.controller == "fixed_time":
                target, reason = ((phase + 1) % len(phase_targets), "scheduled switch") if signal.age >= 28 else (phase, "fixed schedule")
            elif self.actor is not None:
                target = int(actor_targets[junction]) if signal.age >= 8 else phase
                reason = "policy" if signal.age >= 8 else "minimum green"
            else:
                target, reason = choose_phase(scores, blocked, phase, signal.age)
            targets[junction] = target
            lanes = self.sim.lanes_at_signal[junction]
            local_forecast = float(prediction[lanes].sum()) if prediction is not None else None
            junction_frames.append({
                "junction": junction, "x": self.sim.positions[junction][0], "y": self.sim.positions[junction][1],
                "phase": phase + 1, "stage": signal.stage, "target_phase": target + 1,
                "measured_queue": int(measured[lanes].sum()), "forecast_queue": local_forecast,
                "forecast_lanes_used": int(np.count_nonzero(weights[lanes])) if self.controller == "gated_pressure" else (
                    len(lanes) if prediction is not None and self.controller in ("predictive_pressure", "guarded_pressure") else 0
                ),
                "full_lanes_ahead": any(blocked), "reason": reason,
                "differs_from_measured_pressure": bool(signal.stage == "green" and target != counterfactual),
            })
        self.index += 1
        return targets, junction_frames, gate_status, (time.perf_counter() - begin) * 1000, prediction


def simulate_episode(sim, controller, predictor=None, actor=None, on_frame=None):
    decisions = sim.network.duration // DECISION
    runner = LiveController(sim, controller, predictor, actor)
    all_frames, timings, errors = [], [], []
    pending = {}
    spillback_samples = []
    for step in range(decisions):
        features = sim.features()
        spillback_samples.append(int(np.count_nonzero(features[sim.receiving, 1] >= 0.85)))
        matured = pending.pop(step, None)
        if matured is not None:
            prediction, persistence = matured
            errors.append([np.abs(features[:, 0] - prediction).mean(), np.abs(features[:, 0] - persistence).mean()])
        targets, junctions, gate_status, latency, prediction = runner.decide(features)
        if prediction is not None:
            pending[step + 2] = (prediction.copy(), features[:, 0].copy())
        time_sec = step * DECISION
        executed = sim.step(targets)
        for junction in junctions:
            junction["switched_this_interval"] = executed[junction["junction"]]
        frame = {
            "source": "SUMO", "network": sim.network.name, "seed": sim.seed, "scenario": sim.scenario,
            "controller": controller, "time_sec": time_sec, "horizon_sec": 10,
            "forecast_checkpoint": predictor.checkpoint if predictor else None,
            "controller_checkpoint": actor.checkpoint if actor else None,
            "completed_after_interval": sim.arrived, "inference_ms": latency,
            "forecast_gate": gate_status if controller == "gated_pressure" else None,
            "receiving_lanes_at_capacity": spillback_samples[-1],
            "incident_lane": sim.incident if sim.incident_active else None,
            "junctions": junctions,
        }
        all_frames.append(frame)
        timings.append(latency)
        if on_frame is not None and not on_frame(frame):
            break
    return all_frames, {
        "mean_queue": float(np.mean([sum(item["measured_queue"] for item in frame["junctions"]) for frame in all_frames])),
        "mean_receiving_lanes_at_capacity": float(np.mean(spillback_samples)),
        "receiving_lane_seconds_at_capacity": int(sum(spillback_samples) * DECISION),
        "p95_inference_ms": float(np.percentile(timings, 95)),
        "closed_loop_forecast_mae": float(np.mean(errors, axis=0)[0]) if errors else None,
        "closed_loop_persistence_mae": float(np.mean(errors, axis=0)[1]) if errors else None,
        "decision_intervals": len(all_frames),
        "decisions_differing_from_measured_pressure": sum(
            item["differs_from_measured_pressure"] for frame in all_frames for item in frame["junctions"]
        ),
    }
