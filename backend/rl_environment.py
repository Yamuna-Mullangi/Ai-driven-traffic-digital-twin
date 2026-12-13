"""Shared SUMO + TraCI RL Environment, Agent Specs, and Online LSTM Forecaster."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch

from backend.sumo_controller import SUMOTraCIController
from models.lstm_predictor import SUMOIntersectionLSTMForecaster, load_trained_sumo_lstm


@dataclass(frozen=True)
class AgentSpec:
    name: str
    label: str
    algo: str  # "dqn" | "ppo"
    use_lstm: bool
    use_gnn: bool
    use_weather: bool
    use_emergency: bool

    @property
    def state_dim(self) -> int:
        dim = 7  # base current intersection state
        if self.use_lstm:
            dim += 4
        if self.use_gnn:
            dim += 4
        if self.use_weather or self.use_emergency:
            dim += 3
        return dim


AGENT_SPECS: Dict[str, AgentSpec] = {
    "dqn": AgentSpec("dqn", "DQN (Baseline)", "dqn", False, False, False, False),
    "ppo": AgentSpec("ppo", "PPO (No LSTM / No GNN)", "ppo", False, False, False, False),
    "lstm_ppo": AgentSpec("lstm_ppo", "PPO + LSTM", "ppo", True, False, False, False),
    "gnn_ppo": AgentSpec("gnn_ppo", "PPO + GNN", "ppo", False, True, False, False),
    "lstm_gnn_ppo": AgentSpec("lstm_gnn_ppo", "PPO + LSTM + GNN", "ppo", True, True, False, False),
    "full_ppo": AgentSpec(
        "full_ppo",
        "Full Proposed (PPO + LSTM + GNN + Weather + EV)",
        "ppo",
        True,
        True,
        True,
        True,
    ),
}

BASE_FEATURE_NAMES = [
    "ns_queue_norm",
    "ew_queue_norm",
    "ns_wait_norm",
    "ew_wait_norm",
    "avg_speed_norm",
    "phase_ns_green",
    "phase_timer_norm",
]
LSTM_FEATURE_NAMES = [
    "lstm_5s_ns_queue",
    "lstm_5s_ew_queue",
    "lstm_15s_ns_queue",
    "lstm_15s_ew_queue",
]
GNN_FEATURE_NAMES = [
    "gnn_ns_pressure",
    "gnn_ew_pressure",
    "gnn_spillback_risk",
    "gnn_corridor_imbalance",
]
CONTEXT_FEATURE_NAMES = [
    "weather_code",
    "emergency_ns_active",
    "emergency_ew_active",
]


class OnlineSUMOLSTM:
    """Maintains a rolling 6-step window and runs trained SUMOIntersectionLSTMForecaster."""

    def __init__(
        self,
        checkpoint_path: str = "models/checkpoints/sumo_lstm_forecaster.pt",
        require_trained: bool = False,
        seq_len: int = 6,
    ) -> None:
        self.seq_len = seq_len
        self.model: Optional[SUMOIntersectionLSTMForecaster] = None
        self.meta: Dict[str, Any] = {"trained": False}
        self.buffer: Deque[List[float]] = deque(maxlen=seq_len)
        try:
            self.model, self.meta = load_trained_sumo_lstm(
                checkpoint_path, require_trained=require_trained
            )
        except FileNotFoundError:
            if require_trained:
                raise

    def reset(self) -> None:
        self.buffer.clear()
        self._last_sim_time: Optional[float] = None

    @staticmethod
    def _frame_to_row(frame: Dict[str, Any]) -> List[float]:
        app = frame["approaches"]
        ns_cnt = float(app["N"]["count"] + app["S"]["count"])
        ew_cnt = float(app["E"]["count"] + app["W"]["count"])
        ns_q = float(app["N"]["queue"] + app["S"]["queue"])
        ew_q = float(app["E"]["queue"] + app["W"]["queue"])
        avg_spd_mps = float(np.mean([app[a]["avg_speed"] for a in ("N", "S", "E", "W")]))
        phase_ns = 1.0 if frame["signal"]["nsColor"] == "green" else 0.0
        w_code = float(frame["weatherCode"])
        return [ns_cnt, ew_cnt, ns_q, ew_q, avg_spd_mps, phase_ns, w_code]

    def update_and_predict(
        self, frame: Dict[str, Any], push_sample: bool = True
    ) -> Tuple[List[float], List[Dict[str, float]]]:
        """Updates rolling sequence and returns (4-dim normalized RL vector, frontend forecast rows)."""
        row = self._frame_to_row(frame)
        if push_sample or not self.buffer:
            self.buffer.append(row)

        if self.model is None or not self.meta.get("trained", False):
            app = frame["approaches"]
            ns_q = float(app["N"]["queue"] + app["S"]["queue"])
            ew_q = float(app["E"]["queue"] + app["W"]["queue"])
            tot_v = float(sum(app[a]["count"] for a in ("N", "S", "E", "W")))
            spd_kmh = float(frame["summary"]["avgSpeedKmh"])
            rl_vec = [ns_q / 16.0, ew_q / 16.0, ns_q / 16.0, ew_q / 16.0]
            rows = [
                {
                    "horizonMin": h_min,
                    "predictedTotalVehicles": round(tot_v, 1),
                    "predictedNsQueue": round(ns_q, 1),
                    "predictedEwQueue": round(ew_q, 1),
                    "predictedAvgSpeedKmh": round(spd_kmh, 1),
                }
                for h_min in (0.1, 0.25, 0.5)
            ]
            return rl_vec, rows

        seq = list(self.buffer)
        while len(seq) < self.seq_len:
            seq.insert(0, seq[0])

        x_np = np.array(seq, dtype=np.float32)[None, :, :]  # (1, T, 7)
        x_mean = self.meta["x_mean"]
        x_std = self.meta["x_std"]
        y_mean = self.meta["y_mean"]
        y_std = self.meta["y_std"]
        x_norm = (x_np - x_mean) / x_std

        with torch.no_grad():
            pred_norm = self.model(torch.tensor(x_norm, dtype=torch.float32)).numpy()
        pred_raw = np.clip(pred_norm * y_std + y_mean, 0.0, None)[0]  # (3, 4)

        # pred_raw rows: [5s, 15s, 30s]; cols: [total_vehicles, ns_queue, ew_queue, avg_speed_kmh]
        rl_vec = [
            float(pred_raw[0, 1] / 16.0),
            float(pred_raw[0, 2] / 16.0),
            float(pred_raw[1, 1] / 16.0),
            float(pred_raw[1, 2] / 16.0),
        ]
        horizons_min = [0.1, 0.25, 0.5]
        rows = [
            {
                "horizonMin": horizons_min[i],
                "predictedTotalVehicles": round(float(pred_raw[i, 0]), 1),
                "predictedNsQueue": round(float(pred_raw[i, 1]), 1),
                "predictedEwQueue": round(float(pred_raw[i, 2]), 1),
                "predictedAvgSpeedKmh": round(float(pred_raw[i, 3]), 1),
            }
            for i in range(min(3, pred_raw.shape[0]))
        ]
        return rl_vec, rows

    def update_and_predict_causal(
        self, frame: Dict[str, Any], push_sample: bool = True
    ) -> Dict[str, Any]:
        """Causal inference at current simTime returning 6-D speed+queue vector & timestamps."""
        sim_t = float(frame.get("simTime", 0.0))
        if hasattr(self, "_last_sim_time") and self._last_sim_time is not None and sim_t + 1e-6 < self._last_sim_time:
            raise RuntimeError(
                f"Causal violation: simTime moved backwards from {self._last_sim_time} to {sim_t} without reset()."
            )
        self._last_sim_time = sim_t

        _, rows = self.update_and_predict(frame, push_sample=push_sample)
        r5 = rows[0]
        r15 = rows[1] if len(rows) > 1 else rows[0]
        # 6-D causal forecast vector explicitly includes future speeds (+5s, +15s) and directional queues
        vec6 = [
            float(np.clip(r5["predictedAvgSpeedKmh"] / 50.0, 0.0, 2.0)),
            float(np.clip(r15["predictedAvgSpeedKmh"] / 50.0, 0.0, 2.0)),
            float(np.clip(r5["predictedNsQueue"] / 16.0, 0.0, 2.0)),
            float(np.clip(r5["predictedEwQueue"] / 16.0, 0.0, 2.0)),
            float(np.clip(r15["predictedNsQueue"] / 16.0, 0.0, 2.0)),
            float(np.clip(r15["predictedEwQueue"] / 16.0, 0.0, 2.0)),
        ]
        return {
            "vec6": vec6,
            "rows": rows,
            "prediction_timestamp_sec": sim_t,
            "target_timestamps_sec": [round(sim_t + 5.0, 2), round(sim_t + 15.0, 2), round(sim_t + 30.0, 2)],
            "buffer_len": len(self.buffer),
            "trained": bool(self.meta.get("trained", False)),
        }

    def predict_from_history(self, history_seq: Any) -> Dict[str, Any]:
        """Stateless inference from a sequence of 7 compatible SUMO intersection features.

        Expected feature order per step (shape (T, 7) or (B, T, 7)):
          [ns_count, ew_count, ns_queue, ew_queue, avg_speed_mps, phase_ns, weather_code]
        """
        import time

        t0 = time.perf_counter()
        if self.model is None or not self.meta.get("trained", False):
            raise RuntimeError("Trained SUMO LSTM checkpoint is not loaded.")

        arr = np.asarray(history_seq, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3 or arr.shape[2] != 7 or arr.shape[1] < 1:
            raise ValueError(
                f"Expected history shape (T>=1, 7) or (B, T>=1, 7) of intersection features; got {tuple(arr.shape)}"
            )
        if arr.shape[1] < self.seq_len:
            pad_n = self.seq_len - arr.shape[1]
            pad = np.repeat(arr[:, :1, :], pad_n, axis=1)
            arr = np.concatenate([pad, arr], axis=1)
        elif arr.shape[1] > self.seq_len:
            arr = arr[:, -self.seq_len :, :]

        x_norm = (arr - self.meta["x_mean"]) / self.meta["x_std"]
        with torch.no_grad():
            pred_norm = self.model(torch.tensor(x_norm, dtype=torch.float32)).numpy()
        pred_raw = np.clip(pred_norm * self.meta["y_std"] + self.meta["y_mean"], 0.0, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        sample0 = pred_raw[0]
        horizons_sec = [int(h) for h in self.meta.get("horizons_sec", [5, 15, 30])]
        forecasts = [
            {
                "horizonSec": horizons_sec[i],
                "predictedTotalVehicles": round(float(sample0[i, 0]), 2),
                "predictedNsQueue": round(float(sample0[i, 1]), 2),
                "predictedEwQueue": round(float(sample0[i, 2]), 2),
                "predictedAvgSpeedKmh": round(float(sample0[i, 3]), 2),
            }
            for i in range(min(len(horizons_sec), sample0.shape[0]))
        ]
        rl_vec = [
            round(float(sample0[0, 1] / 16.0), 5),
            round(float(sample0[0, 2] / 16.0), 5),
            round(float(sample0[1, 1] / 16.0), 5),
            round(float(sample0[1, 2] / 16.0), 5),
        ]
        return {
            "source": "sumo_intersection_lstm",
            "featureColumns": [
                "ns_count",
                "ew_count",
                "ns_queue",
                "ew_queue",
                "avg_speed_mps",
                "phase_ns",
                "weather_code",
            ],
            "horizonsSec": horizons_sec,
            "forecasts": forecasts,
            "rlVector4d": rl_vec,
            "inferenceTimeMs": round(elapsed_ms, 3),
        }


SUMOLSTMInferenceService = OnlineSUMOLSTM


def build_agent_state(
    frame: Dict[str, Any],
    agent_type: str,
    lstm_rl_vec: Optional[List[float]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Constructs the exact state vector and feature names for any RL agent variant."""
    spec = AGENT_SPECS[agent_type]
    app = frame["approaches"]
    ns_q = (app["N"]["queue"] + app["S"]["queue"]) / 16.0
    ew_q = (app["E"]["queue"] + app["W"]["queue"]) / 16.0
    ns_w = (app["N"]["avg_wait"] + app["S"]["avg_wait"]) / 60.0
    ew_w = (app["E"]["avg_wait"] + app["W"]["avg_wait"]) / 60.0
    avg_spd = float(np.mean([app[a]["avg_speed"] for a in ("N", "S", "E", "W")])) / 14.0
    phase_ns = 1.0 if frame["signal"]["nsColor"] == "green" else 0.0
    phase_timer = min(1.0, float(frame["signal"]["phaseTimer"]) / 45.0)

    vals: List[float] = [ns_q, ew_q, ns_w, ew_w, avg_spd, phase_ns, phase_timer]
    names: List[str] = list(BASE_FEATURE_NAMES)

    if spec.use_lstm:
        lvec = lstm_rl_vec if lstm_rl_vec is not None else [ns_q, ew_q, ns_q, ew_q]
        vals.extend(float(v) for v in lvec[:4])
        names.extend(LSTM_FEATURE_NAMES)

    if spec.use_gnn:
        spatial = frame.get("gnnSpatialVector", [0.0, 0.0, 0.0, 0.0])
        vals.extend(float(v) for v in spatial[:4])
        names.extend(GNN_FEATURE_NAMES)

    if spec.use_weather or spec.use_emergency:
        weather_code = float(frame["weatherCode"]) if spec.use_weather else 0.0
        ev_ns = (
            1.0
            if (spec.use_emergency and frame["emergency"]["active"] and frame["emergency"]["approach"] in ("N", "S"))
            else 0.0
        )
        ev_ew = (
            1.0
            if (spec.use_emergency and frame["emergency"]["active"] and frame["emergency"]["approach"] in ("E", "W"))
            else 0.0
        )
        vals.extend([weather_code, ev_ns, ev_ew])
        names.extend(CONTEXT_FEATURE_NAMES)

    return np.array(vals, dtype=np.float32), names


def compute_flow_reward(
    prev_total_wait: float,
    curr_total_wait: float,
    total_queue: float,
    throughput_delta: int,
    ev_wait_sec: float,
    co2_rate_gps: float,
    did_switch: bool,
    mean_wait: float = 0.0,
) -> float:
    """Balanced multi-objective traffic signal reward."""
    delta_wait = curr_total_wait - prev_total_wait
    return float(
        -0.05 * delta_wait
        - 0.22 * total_queue
        - 0.12 * mean_wait
        + 1.40 * throughput_delta
        - 1.80 * ev_wait_sec
        - (0.65 if did_switch else 0.0)
        - 0.008 * co2_rate_gps
    )


class SUMOTrafficRLEnv:
    """Clean Gymnasium-style SUMO+TraCI environment shared by RL training & evaluation."""

    def __init__(
        self,
        agent_type: str = "full_ppo",
        decision_interval_sec: float = 5.0,
        seed: int = 42,
        weather: str = "clear",
        demand_scale: float = 1.0,
        require_trained_encoders: bool = True,
    ) -> None:
        if agent_type not in AGENT_SPECS:
            raise ValueError(f"Unknown agent_type '{agent_type}'. Expected one of {list(AGENT_SPECS)}.")
        self.spec = AGENT_SPECS[agent_type]
        self.decision_steps = max(10, int(round(decision_interval_sec * 10)))
        self.ctrl = SUMOTraCIController(
            seed=seed,
            require_trained_gnn=(self.spec.use_gnn and require_trained_encoders),
            demand_scale=demand_scale,
            emergency_priority_enabled=self.spec.use_emergency,
        )
        self.ctrl.weather = weather
        self.lstm = (
            OnlineSUMOLSTM(require_trained=require_trained_encoders)
            if self.spec.use_lstm
            else None
        )
        self.last_frame: Optional[Dict[str, Any]] = None
        self.last_lstm_vec: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.prev_tp = 0
        self.prev_total_wait = 0.0

    def reset(
        self,
        seed: Optional[int] = None,
        weather: Optional[str] = None,
        demand_scale: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if self.ctrl.started:
            self.ctrl.close()
        if seed is not None:
            self.ctrl.seed = seed
        if weather is not None:
            self.ctrl.weather = weather
        if self.lstm is not None:
            self.lstm.reset()
        self.ctrl.start(demand_scale=demand_scale)
        self.prev_tp = 0
        self.prev_total_wait = 0.0
        # Advance 1 step to initialize TraCI frame
        frame = self.ctrl.step()
        self.last_frame = frame
        if self.lstm is not None:
            self.last_lstm_vec, _ = self.lstm.update_and_predict(frame, push_sample=True)
        state, _ = build_agent_state(frame, self.spec.name, self.last_lstm_vec)
        return state, {"frame": frame}

    def step(
        self,
        action: int,
        ev_dispatch_at_step: Optional[Tuple[int, str]] = None,
        current_step_base: int = 0,
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        assert self.last_frame is not None
        switched = False
        if action == 1:
            switched = self.ctrl.request_phase_switch()

        wait_samples = []
        queue_samples = []
        frame = self.last_frame
        for offset in range(self.decision_steps):
            global_step = current_step_base + offset
            if ev_dispatch_at_step is not None and global_step == ev_dispatch_at_step[0]:
                self.ctrl.dispatch_emergency(ev_dispatch_at_step[1])
            frame = self.ctrl.step()
            if frame["vehicles"]:
                wait_samples.append(float(np.mean([v["waitingTime"] for v in frame["vehicles"]])))
            queue_samples.append(float(frame["summary"]["totalQueue"]))

        self.last_frame = frame
        if self.lstm is not None:
            self.last_lstm_vec, _ = self.lstm.update_and_predict(frame, push_sample=True)

        curr_total_wait = sum(v["waitingTime"] for v in frame["vehicles"])
        mean_q = float(np.mean(queue_samples)) if queue_samples else float(frame["summary"]["totalQueue"])
        mean_w = float(np.mean(wait_samples)) if wait_samples else 0.0
        tp_delta = int(frame["throughputTotal"]) - self.prev_tp
        self.prev_tp = int(frame["throughputTotal"])

        reward = compute_flow_reward(
            self.prev_total_wait,
            curr_total_wait,
            mean_q,
            tp_delta,
            float(frame["emergency"]["waitSec"]) if self.spec.use_emergency else 0.0,
            float(frame["emissions"]["co2RateGps"]),
            switched,
            mean_wait=mean_w,
        )
        self.prev_total_wait = curr_total_wait

        next_state, _ = build_agent_state(frame, self.spec.name, self.last_lstm_vec)
        info = {
            "frame": frame,
            "switched": switched,
            "allow_switch": bool(frame["signal"]["canSwitch"]),
            "throughput_delta": tp_delta,
            "throughput_total": int(frame["throughputTotal"]),
            "mean_wait": mean_w,
            "mean_queue": mean_q,
        }
        return next_state, reward, info

    def close(self) -> None:
        self.ctrl.close()


def resolve_ablation_variant(
    use_lstm: bool = True,
    use_gnn: bool = True,
    use_weather: bool = True,
    use_emergency: bool = True,
) -> str:
    """Maps boolean ablation flags strictly to the corresponding trained RL agent."""
    if not use_lstm and not use_gnn:
        return "ppo"
    if use_lstm and not use_gnn:
        return "lstm_ppo"
    if not use_lstm and use_gnn:
        return "gnn_ppo"
    if use_weather or use_emergency:
        return "full_ppo"
    return "lstm_gnn_ppo"


class IntegratedLSTMGNNPPOController:
    """Closed-loop integrated controller assembling S(t) = [X(t), L(t), G(t), W(t), E(t)].

    Supports explicit runtime ablation switches (use_lstm, use_gnn, use_weather,
    use_emergency), verifies checkpoint input dimension matches S(t), executes
    safe phase actions via SUMO+TraCI, and logs predicted-vs-actual traffic pairs.
    """

    def __init__(
        self,
        use_lstm: bool = True,
        use_gnn: bool = True,
        use_weather: bool = True,
        use_emergency: bool = True,
        require_trained_encoders: bool = True,
    ) -> None:
        import os
        from models.rl_agents import PPOActorCritic

        self.use_lstm = bool(use_lstm)
        self.use_gnn = bool(use_gnn)
        self.use_weather = bool(use_weather)
        self.use_emergency = bool(use_emergency)
        self.variant = resolve_ablation_variant(
            self.use_lstm, self.use_gnn, self.use_weather, self.use_emergency
        )
        self.spec = AGENT_SPECS[self.variant]

        ckpt_path = f"models/checkpoints/sumo_{self.variant}_agent.pt"
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Missing PPO checkpoint '{ckpt_path}' for variant '{self.variant}'.")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_dim = int(payload["state_dim"])
        if ckpt_dim != self.spec.state_dim:
            raise RuntimeError(
                f"Dimension mismatch for '{self.variant}': checkpoint has {ckpt_dim}, expected {self.spec.state_dim}."
            )
        self.policy = PPOActorCritic(state_dim=ckpt_dim, action_dim=2, hidden_dim=64)
        self.policy.load_state_dict(payload["state_dict"])
        self.policy.eval()
        self.checkpoint_path = ckpt_path

        self.lstm = OnlineSUMOLSTM(require_trained=require_trained_encoders) if self.use_lstm else None
        self.last_lstm_vec: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.last_lstm_rows: List[Dict[str, float]] = []

    def reset(self) -> None:
        if self.lstm is not None:
            self.lstm.reset()
        self.last_lstm_vec = [0.0, 0.0, 0.0, 0.0]
        self.last_lstm_rows = []

    def observe(self, frame: Dict[str, Any], push_lstm: bool = True) -> Dict[str, Any]:
        """Builds S(t) = [X(t), L(t), G(t), W(t), E(t)] with component breakdown."""
        if self.use_lstm and self.lstm is not None:
            self.last_lstm_vec, self.last_lstm_rows = self.lstm.update_and_predict(frame, push_sample=push_lstm)
        else:
            self.last_lstm_vec = []
            self.last_lstm_rows = []

        state_vec, feat_names = build_agent_state(
            frame,
            self.variant,
            self.last_lstm_vec if self.use_lstm else None,
        )
        if len(state_vec) != self.spec.state_dim:
            raise RuntimeError(f"State dim mismatch: got {len(state_vec)}, expected {self.spec.state_dim}")

        x_t = [round(float(v), 5) for v in state_vec[:7]]
        idx = 7
        l_t: List[float] = []
        if self.use_lstm:
            l_t = [round(float(v), 5) for v in state_vec[idx : idx + 4]]
            idx += 4
        g_t: List[float] = []
        if self.use_gnn:
            g_t = [round(float(v), 5) for v in state_vec[idx : idx + 4]]
            idx += 4
        w_t: List[float] = []
        e_t: List[float] = []
        if self.use_weather or self.use_emergency:
            w_t = [round(float(state_vec[idx]), 5)] if self.use_weather else []
            e_t = [round(float(state_vec[idx + 1]), 5), round(float(state_vec[idx + 2]), 5)] if self.use_emergency else []

        return {
            "variant": self.variant,
            "state_dim": self.spec.state_dim,
            "feature_names": feat_names,
            "X_t": x_t,
            "L_t": l_t,
            "G_t": g_t,
            "W_t": w_t,
            "E_t": e_t,
            "S_t": [round(float(v), 5) for v in state_vec],
            "state_np": state_vec,
            "lstm_rows": list(self.last_lstm_rows),
            "intended_models": {
                "lstm_active": self.use_lstm and self.lstm is not None and bool(self.lstm.meta.get("trained", False)),
                "gnn_active": self.use_gnn and bool(frame.get("gnnCheckpointVerified", False)),
                "weather_active": self.use_weather,
                "emergency_active": self.use_emergency,
                "ppo_checkpoint": self.checkpoint_path,
                "ppo_input_dim": int(self.policy.state_dim),
            },
        }

    def select_action(self, obs: Dict[str, Any], frame: Dict[str, Any], deterministic: bool = True) -> Tuple[int, bool]:
        """Selects safe discrete action {0: KEEP, 1: SWITCH} honoring min_green & EV priority."""
        allow_switch = bool(frame["signal"]["canSwitch"])
        ev = frame["emergency"]
        ev_preempt = (
            self.use_emergency
            and ev["active"]
            and allow_switch
            and (
                (ev["approach"] in ("N", "S") and frame["signal"]["nsColor"] != "green")
                or (ev["approach"] in ("E", "W") and frame["signal"]["ewColor"] != "green")
            )
        )
        if ev_preempt:
            return 1, True
        # Hold green corridor while an inbound EV already has green (avoid unsafe cut-off)
        ev_act = frame.get("emergencyActive") or {}
        ev_status = ev_act.get("status", "cleared")
        ev_hold = (
            self.use_emergency
            and ev["active"]
            and ev_status != "clearing"
            and (
                (ev["approach"] in ("N", "S") and frame["signal"]["nsColor"] == "green")
                or (ev["approach"] in ("E", "W") and frame["signal"]["ewColor"] == "green")
            )
        )
        if ev_hold:
            return 0, True
        s_t = torch.tensor(obs["state_np"], dtype=torch.float32)
        action, _, _ = self.policy.select_action(s_t, deterministic=deterministic, allow_switch=allow_switch)
        return int(action), False


@dataclass(frozen=True)
class RewardWeights:
    """Configurable normalized weights for Task 4 RL reward design & sensitivity."""

    name: str = "balanced"
    w_queue: float = 0.45
    w_wait: float = 0.35
    w_throughput: float = 0.55
    w_switch: float = 0.25
    w_co2: float = 0.0
    w_ev: float = 0.0


GYM_BASE_FEATURE_NAMES = [
    "ns_count_norm",
    "ew_count_norm",
    "ns_queue_norm",
    "ew_queue_norm",
    "ns_wait_norm",
    "ew_wait_norm",
    "avg_speed_norm",
    "ns_occupancy_norm",
    "ew_occupancy_norm",
    "phase_ns_green",
    "phase_timer_norm",
]


def compute_normalized_rl_reward(
    prev_total_wait: float,
    curr_total_wait: float,
    mean_queue: float,
    mean_wait: float,
    throughput_delta: int,
    did_switch: bool,
    co2_rate_gps: float = 0.0,
    ev_wait_sec: float = 0.0,
    weights: RewardWeights = RewardWeights(),
) -> float:
    """Normalized multi-term traffic reward (queues, waits, throughput, switches + optional CO2/EV)."""
    wait_delta = curr_total_wait - prev_total_wait
    q_term = -min(2.0, mean_queue / 16.0)
    w_term = -(min(2.0, mean_wait / 30.0) + max(-1.0, min(1.0, wait_delta / 60.0)))
    tp_term = min(2.0, throughput_delta / 4.0)
    sw_term = -1.0 if did_switch else 0.0
    co2_term = -min(2.0, co2_rate_gps / 80.0)
    ev_term = -min(2.0, ev_wait_sec / 10.0)
    return float(
        weights.w_queue * q_term
        + weights.w_wait * w_term
        + weights.w_throughput * tp_term
        + weights.w_switch * sw_term
        + weights.w_co2 * co2_term
        + weights.w_ev * ev_term
    )


def build_gym_observation(
    frame: Dict[str, Any],
    include_extensions: bool = False,
    lstm_vec: Optional[List[float]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Constructs 11-D core state (plus optional +11-D LSTM/GNN/Weather/EV extension = 22-D)."""
    app = frame["approaches"]
    ns_cnt = float(np.clip((app["N"]["count"] + app["S"]["count"]) / 24.0, 0.0, 2.0))
    ew_cnt = float(np.clip((app["E"]["count"] + app["W"]["count"]) / 24.0, 0.0, 2.0))
    ns_q = float(np.clip((app["N"]["queue"] + app["S"]["queue"]) / 16.0, 0.0, 2.0))
    ew_q = float(np.clip((app["E"]["queue"] + app["W"]["queue"]) / 16.0, 0.0, 2.0))
    ns_w = float(np.clip((app["N"]["avg_wait"] + app["S"]["avg_wait"]) / 60.0, 0.0, 2.0))
    ew_w = float(np.clip((app["E"]["avg_wait"] + app["W"]["avg_wait"]) / 60.0, 0.0, 2.0))
    avg_spd = float(np.clip(np.mean([app[a]["avg_speed"] for a in ("N", "S", "E", "W")]) / 14.0, 0.0, 2.0))
    ns_occ = float(np.clip(((app["N"]["occupancyPct"] + app["S"]["occupancyPct"]) / 2.0) / 100.0, 0.0, 2.0))
    ew_occ = float(np.clip(((app["E"]["occupancyPct"] + app["W"]["occupancyPct"]) / 2.0) / 100.0, 0.0, 2.0))
    phase_ns = 1.0 if frame["signal"]["nsColor"] == "green" else 0.0
    phase_timer = float(np.clip(float(frame["signal"]["phaseTimer"]) / 45.0, 0.0, 2.0))

    vals = [ns_cnt, ew_cnt, ns_q, ew_q, ns_w, ew_w, avg_spd, ns_occ, ew_occ, phase_ns, phase_timer]
    names = list(GYM_BASE_FEATURE_NAMES)

    if include_extensions:
        lvec = lstm_vec if (lstm_vec is not None and len(lstm_vec) >= 4) else [ns_q, ew_q, ns_q, ew_q]
        spatial = frame.get("gnnSpatialVector", [0.0, 0.0, 0.0, 0.0])
        w_code = float(np.clip(float(frame.get("weatherCode", 0.0)), 0.0, 2.0))
        ev = frame.get("emergency", {})
        ev_ns = 1.0 if (ev.get("active") and ev.get("approach") in ("N", "S")) else 0.0
        ev_ew = 1.0 if (ev.get("active") and ev.get("approach") in ("E", "W")) else 0.0
        vals.extend(float(np.clip(v, -2.0, 2.0)) for v in lvec[:4])
        vals.extend(float(np.clip(v, -2.0, 2.0)) for v in spatial[:4])
        vals.extend([w_code, ev_ns, ev_ew])
        names.extend(LSTM_FEATURE_NAMES + GNN_FEATURE_NAMES + CONTEXT_FEATURE_NAMES)

    return np.array(vals, dtype=np.float32), names


PHASE5_ABLATION_MODES: Dict[str, Tuple[bool, bool]] = {
    "ppo_only": (False, False),
    "lstm_ppo": (True, False),
    "gnn_ppo": (False, True),
    "lstm_gnn_ppo": (True, True),
}

PHASE5_ABLATION_DIMS: Dict[str, int] = {
    "ppo_only": 11,
    "lstm_ppo": 17,
    "gnn_ppo": 15,
    "lstm_gnn_ppo": 21,
}

PHASE5_LSTM_FEATURE_NAMES = [
    "lstm_5s_speed_norm",
    "lstm_15s_speed_norm",
    "lstm_5s_ns_queue_norm",
    "lstm_5s_ew_queue_norm",
    "lstm_15s_ns_queue_norm",
    "lstm_15s_ew_queue_norm",
]


def build_phase5_fused_state(
    frame: Dict[str, Any],
    ablation_mode: str = "lstm_gnn_ppo",
    lstm_vec6: Optional[List[float]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Constructs validated Phase 5 fused state vector S(t) = [X_core(11), L(6)?, G(4)?]."""
    if ablation_mode not in PHASE5_ABLATION_MODES:
        raise ValueError(f"Unsupported ablation_mode '{ablation_mode}'.")
    use_lstm, use_gnn = PHASE5_ABLATION_MODES[ablation_mode]

    base_vec, base_names = build_gym_observation(frame, include_extensions=False)
    vals: List[float] = base_vec.tolist()
    names: List[str] = list(base_names)

    if use_lstm:
        if lstm_vec6 is None or len(lstm_vec6) != 6:
            raise ValueError(
                f"Expected 6-D causal LSTM prediction vector for '{ablation_mode}', got {lstm_vec6}"
            )
        vals.extend(float(np.clip(v, -2.0, 2.0)) for v in lstm_vec6)
        names.extend(PHASE5_LSTM_FEATURE_NAMES)

    if use_gnn:
        if not frame.get("gnnCheckpointVerified", False):
            raise RuntimeError(
                f"GNN checkpoint not verified on SUMO controller frame while running '{ablation_mode}'."
            )
        spatial = frame.get("gnnSpatialVector")
        if spatial is None or len(spatial) != 4:
            raise ValueError(f"Expected 4-D SUMO GNN spatial embedding, got {spatial}")
        vals.extend(float(np.clip(v, -2.0, 2.0)) for v in spatial)
        names.extend(GNN_FEATURE_NAMES)

    vec = np.array(vals, dtype=np.float32)
    expected_dim = PHASE5_ABLATION_DIMS[ablation_mode]
    if vec.shape != (expected_dim,) or not np.isfinite(vec).all():
        raise RuntimeError(
            f"Invalid fused Phase 5 state for '{ablation_mode}': shape={vec.shape}, finite={bool(np.isfinite(vec).all())}"
        )
    return vec, names


class GymSUMOSignalEnv(gym.Env):
    """Gymnasium-compatible SUMO + TraCI traffic signal environment (Phase 4)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        episode_sec: float = 180.0,
        decision_interval_sec: float = 3.0,
        seed: int = 42,
        weather: str = "clear",
        demand_scale: float = 1.35,
        include_extensions: bool = False,
        reward_weights: RewardWeights = RewardWeights(),
        ablation_mode: Optional[str] = None,
        require_trained_encoders: bool = False,
    ) -> None:
        super().__init__()
        self.episode_sec = float(episode_sec)
        self.decision_interval_sec = float(decision_interval_sec)
        self.decision_steps = max(5, int(round(decision_interval_sec * 10)))
        self.max_decisions = max(2, int(round(episode_sec / decision_interval_sec)))
        self.include_extensions = include_extensions
        self.reward_weights = reward_weights
        self.ablation_mode = ablation_mode

        if ablation_mode is not None:
            if ablation_mode not in PHASE5_ABLATION_MODES:
                raise ValueError(f"Unsupported ablation_mode '{ablation_mode}'. Choose from {list(PHASE5_ABLATION_MODES)}.")
            self.use_lstm, self.use_gnn = PHASE5_ABLATION_MODES[ablation_mode]
            self.obs_dim = PHASE5_ABLATION_DIMS[ablation_mode]
            low_val = -2.0 if self.use_gnn else 0.0
        else:
            self.use_lstm = False
            self.use_gnn = False
            self.obs_dim = 22 if include_extensions else 11
            low_val = -2.0 if include_extensions else 0.0

        self.observation_space = spaces.Box(
            low=low_val, high=2.0, shape=(self.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)  # 0: KEEP_PHASE, 1: SAFE_SWITCH_PHASE

        self.lstm = (
            OnlineSUMOLSTM(require_trained=require_trained_encoders)
            if (ablation_mode is not None and self.use_lstm)
            else None
        )
        self.ctrl = SUMOTraCIController(
            seed=seed,
            require_trained_gnn=(self.use_gnn and require_trained_encoders) if ablation_mode is not None else False,
            demand_scale=demand_scale,
            emergency_priority_enabled=(reward_weights.w_ev > 0.0),
        )
        self.ctrl.weather = weather
        self.last_frame: Optional[Dict[str, Any]] = None
        self.decision_count = 0
        self.prev_tp = 0
        self.prev_total_wait = 0.0
        self._ep_waits: List[float] = []
        self._ep_queues: List[float] = []
        self._ep_delays: List[float] = []
        self._ep_rewards: List[float] = []

    def _encode_observation(self, frame: Dict[str, Any]) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        if self.ablation_mode is None:
            obs, feat_names = build_gym_observation(frame, include_extensions=self.include_extensions)
            return obs, feat_names, {}

        lstm_out: Optional[Dict[str, Any]] = None
        if self.use_lstm:
            if self.lstm is None:
                raise RuntimeError("LSTM enabled for Phase 5 ablation but OnlineSUMOLSTM was not initialized.")
            lstm_out = self.lstm.update_and_predict_causal(frame, push_sample=True)

        obs, feat_names = build_phase5_fused_state(
            frame,
            ablation_mode=self.ablation_mode,
            lstm_vec6=lstm_out["vec6"] if lstm_out is not None else None,
        )
        meta = {
            "ablation_mode": self.ablation_mode,
            "use_lstm": self.use_lstm,
            "use_gnn": self.use_gnn,
            "lstm_trained": bool(lstm_out["trained"]) if lstm_out is not None else False,
            "gnn_checkpoint_verified": bool(frame.get("gnnCheckpointVerified", False)),
            "gnn_node_order": list(getattr(self.ctrl, "gnn_node_order", ["J0", "N_in", "S_in", "E_in", "W_in"])),
            "prediction_timestamp_sec": lstm_out["prediction_timestamp_sec"] if lstm_out is not None else float(frame.get("simTime", 0.0)),
            "target_timestamps_sec": lstm_out["target_timestamps_sec"] if lstm_out is not None else [],
            "lstm_rows": lstm_out["rows"] if lstm_out is not None else [],
        }
        return obs, feat_names, meta

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if self.ctrl.started:
            self.ctrl.close()
        if seed is not None:
            self.ctrl.seed = int(seed)
        opts = options or {}
        if "weather" in opts:
            self.ctrl.weather = str(opts["weather"])
        demand_scale = float(opts["demand_scale"]) if "demand_scale" in opts else None

        self.ctrl.start(demand_scale=demand_scale)
        if self.lstm is not None:
            self.lstm.reset()
        frame = self.ctrl.step()
        self.last_frame = frame
        self.decision_count = 0
        self.prev_tp = 0
        self.prev_total_wait = 0.0
        self._ep_waits.clear()
        self._ep_queues.clear()
        self._ep_delays.clear()
        self._ep_rewards.clear()

        obs, feat_names, fusion_meta = self._encode_observation(frame)
        return obs, {
            "frame": frame,
            "feature_names": feat_names,
            "allow_switch": bool(frame["signal"]["canSwitch"]),
            "fusion_metadata": fusion_meta,
        }

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.last_frame is not None, "Call reset() before step()"
        act = int(action)
        if act not in (0, 1):
            raise ValueError(f"Invalid action {action}; expected 0 or 1")

        switched = False
        if act == 1:
            switched = self.ctrl.request_phase_switch()

        w_samples, q_samples, d_samples = [], [], []
        frame = self.last_frame
        for _ in range(self.decision_steps):
            frame = self.ctrl.step()
            q_samples.append(float(frame["summary"]["totalQueue"]))
            if frame["vehicles"]:
                w_samples.append(float(np.mean([v["waitingTime"] for v in frame["vehicles"]])))
                v_free = max(2.0, 13.89 * frame["weatherPhysics"]["speedLimitFactor"]) if "weatherPhysics" in frame else 13.89
                d_samples.append(float(np.mean([max(0.0, 1.0 - v["speed"] / v_free) for v in frame["vehicles"]]) * self.decision_interval_sec))

        self.last_frame = frame
        self.decision_count += 1

        curr_total_wait = sum(v["waitingTime"] for v in frame["vehicles"])
        mean_q = float(np.mean(q_samples)) if q_samples else float(frame["summary"]["totalQueue"])
        mean_w = float(np.mean(w_samples)) if w_samples else 0.0
        mean_d = float(np.mean(d_samples)) if d_samples else 0.0
        tp_delta = int(frame["throughputTotal"]) - self.prev_tp
        self.prev_tp = int(frame["throughputTotal"])

        reward = compute_normalized_rl_reward(
            self.prev_total_wait,
            curr_total_wait,
            mean_q,
            mean_w,
            tp_delta,
            switched,
            co2_rate_gps=float(frame["emissions"]["co2RateGps"]),
            ev_wait_sec=float(frame["emergency"]["waitSec"]),
            weights=self.reward_weights,
        )
        self.prev_total_wait = curr_total_wait

        self._ep_waits.append(mean_w)
        self._ep_queues.append(mean_q)
        self._ep_delays.append(mean_d)
        self._ep_rewards.append(reward)

        terminated = False
        truncated = self.decision_count >= self.max_decisions
        obs, feat_names, fusion_meta = self._encode_observation(frame)

        ep_stats = {
            "episode_reward": round(float(sum(self._ep_rewards)), 4),
            "avg_wait_sec": round(float(np.mean(self._ep_waits)), 4),
            "avg_queue_veh": round(float(np.mean(self._ep_queues)), 4),
            "avg_delay_sec": round(float(np.mean(self._ep_delays)), 4),
            "avg_travel_time_sec": round(float(frame["avgTravelTimeSec"]), 4),
            "throughput_veh": int(frame["throughputTotal"]),
            "executed_switches": int(self.ctrl.executed_switches),
            "blocked_early_switches": int(self.ctrl.blocked_early_switches),
            "yellow_transitions": int(self.ctrl.yellow_transitions),
            "all_red_transitions": int(self.ctrl.all_red_transitions),
        }
        info = {
            "frame": frame,
            "feature_names": feat_names,
            "switched": switched,
            "allow_switch": bool(frame["signal"]["canSwitch"]),
            "episode_statistics": ep_stats,
            "fusion_metadata": fusion_meta,
        }
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self.ctrl.close()


class Phase4RLInferenceController:
    """Loads saved Phase 4 PPO or DQN checkpoint for safe masked TraCI inference."""

    def __init__(self, checkpoint_path: str = "models/checkpoints/phase4_ppo_agent.pt") -> None:
        import os
        from models.rl_agents import DQNetwork, PPOActorCritic

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.algo = str(payload["algo"])
        self.state_dim = int(payload["state_dim"])
        self.include_extensions = bool(payload.get("include_extensions", False))
        self.ablation_mode = payload.get("ablation_mode")

        if self.algo == "ppo":
            self.net: torch.nn.Module = PPOActorCritic(state_dim=self.state_dim, action_dim=2, hidden_dim=64)
        elif self.algo == "dqn":
            self.net = DQNetwork(state_dim=self.state_dim, action_dim=2, hidden_dim=64)
        else:
            raise ValueError(f"Unsupported algo '{self.algo}'")
        self.net.load_state_dict(payload["state_dict"])
        self.net.eval()
        self.checkpoint_path = checkpoint_path

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, allow_switch: bool = True) -> int:
        if not allow_switch:
            return 0
        s_t = torch.tensor(obs, dtype=torch.float32)
        if self.algo == "ppo":
            act, _, _ = self.net.select_action(s_t, deterministic=True, allow_switch=True)
            return int(act)
        q_vals = self.net(s_t.unsqueeze(0)).squeeze(0)
        return int(torch.argmax(q_vals).item())


Phase5RLInferenceController = Phase4RLInferenceController
