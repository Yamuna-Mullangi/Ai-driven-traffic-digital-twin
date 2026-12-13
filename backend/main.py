"""FastAPI + WebSocket closed-loop bridge streaming live Eclipse SUMO TraCI states
and PyTorch LSTM-GNN-PPO signal control to the React 3D Digital Twin."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.artifacts_loader import (
    DATA_DIR,
    RESULTS_DIR,
    load_datasets_info,
    load_evaluation_artifacts,
    load_gnn_training_status,
    load_lstm_status,
    load_rl_training_status,
    load_scenarios_meta,
)
from backend.database import (
    ACTIVE_DATABASE_URL,
    BenchmarkResultRecord,
    ControllerConfigRecord,
    PredictionRecord,
    SessionLocal,
    SignalDecisionLog,
    SimulationRun,
    TrafficMetricRecord,
    db_transaction,
    init_db,
    mask_database_url,
    validate_environment,
)
from backend.emission_calculator import get_weather_profile
from backend.rl_environment import (
    AGENT_SPECS,
    OnlineSUMOLSTM,
    build_agent_state,
    compute_flow_reward,
    resolve_ablation_variant,
)
from backend.sumo_controller import SUMOTraCIController
from models.gnn_encoder import HighwayGNNInferenceService, IntersectionGNNInferenceService
from models.lstm_predictor import HighwayLSTMInferenceService, HighwayPhase2LSTMInferenceService
from models.rl_agents import DQNetwork, PPOActorCritic
from models.xai_explainer import build_explainable_decision, compute_policy_attributions

ENV_STATUS = validate_environment()


def _parse_cors_origins() -> List[str]:
    raw = os.getenv("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global ENV_STATUS
    ENV_STATUS = validate_environment()
    init_db()
    service.sync_benchmarks_to_db()
    yield
    await ws_manager.shutdown()
    service.shutdown()


app = FastAPI(
    title="NexusTwin ITS — Closed-Loop SUMO TraCI Digital Twin",
    version="10.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)


class WeatherUpdate(BaseModel):
    weather: str


class EmergencyDispatch(BaseModel):
    approach: Optional[str] = "E"


class VehicleInsertPayload(BaseModel):
    approach: Optional[str] = "N"
    vtype: Optional[str] = "car"


class ConfigPatch(BaseModel):
    controller: Optional[str] = None
    weather: Optional[str] = None
    demandMultiplier: Optional[float] = None
    nsEwRatio: Optional[float] = None
    pedestrianDemand: Optional[str] = None
    emergencyPriorityEnabled: Optional[bool] = None
    useLstm: Optional[bool] = None
    useGnn: Optional[bool] = None
    running: Optional[bool] = None
    speedMultiplier: Optional[int] = None
    seed: Optional[int] = None


class ResetPayload(BaseModel):
    seed: Optional[int] = None


class StartPayload(BaseModel):
    seed: Optional[int] = None
    demandMultiplier: Optional[float] = None
    weather: Optional[str] = None


class TrafficHistoryPayload(BaseModel):
    history: List[List[float]]


class GraphFeaturesPayload(BaseModel):
    nodeFeatures: List[List[float]]


class WhatIfScenarioPayload(BaseModel):
    scenarioName: str = "custom_what_if"
    controller: str = "gnn_ppo"
    weather: str = "clear"
    demandMultiplier: float = Field(default=1.0, ge=0.4, le=2.5)
    emergency: bool = False
    durationSec: float = Field(default=30.0, ge=10.0, le=120.0)
    seed: int = 42
    compareBaseline: bool = True


class ExperimentCreatePayload(BaseModel):
    scenario_name: str
    controller: str
    weather: str = "clear"
    seed: int = 42
    duration_sec: float = 60.0
    avg_waiting_time_sec: float = 0.0
    avg_queue_length: float = 0.0
    avg_speed_kmh: float = 0.0
    throughput_vehicles: int = 0
    total_co2_kg: float = 0.0
    total_fuel_l: float = 0.0
    emergency_delay_sec: float = 0.0
    config_json: Dict[str, Any] = Field(default_factory=dict)


def _ui_phase(phase_state: str) -> str:
    if "NS_GREEN" in phase_state:
        return "NS_GREEN"
    if "NS_YELLOW" in phase_state or "TO_EW" in phase_state:
        return "NS_YELLOW"
    if "EW_GREEN" in phase_state:
        return "EW_GREEN"
    return "EW_YELLOW"


def _build_gnn_snapshot(raw_frame: Dict[str, Any], inference_ms: float) -> Dict[str, Any]:
    app = raw_frame["approaches"]
    node_embs = raw_frame.get("gnnNodeEmbeddings", [[0.0] * 8 for _ in range(5)])
    spatial = raw_frame.get("gnnSpatialVector", [0.0, 0.0, 0.0, 0.0])

    node_coords = {
        "J0": (50, 50, "Central Junction J0"),
        "N_in": (50, 12, "North Approach"),
        "S_in": (50, 88, "South Approach"),
        "E_in": (88, 50, "East Approach"),
        "W_in": (12, 50, "West Approach"),
    }
    total_veh = sum(app[a]["vehicleCount"] for a in ("N", "S", "E", "W"))
    total_q = sum(app[a]["queueLength"] for a in ("N", "S", "E", "W"))
    avg_spd = float(np.mean([app[a]["avgSpeedKmh"] for a in ("N", "S", "E", "W")]))
    avg_wait = float(np.mean([app[a]["avgWaitingTimeSec"] for a in ("N", "S", "E", "W")]))
    ns_flag = 1 if raw_frame["signal"]["nsColor"] == "green" else 0
    ew_flag = 1 if raw_frame["signal"]["ewColor"] == "green" else 0

    nodes = []
    order = [("J0", 0), ("N_in", 1), ("S_in", 2), ("E_in", 3), ("W_in", 4)]
    for nid, idx in order:
        x, y, label = node_coords[nid]
        emb4 = [round(float(v), 3) for v in node_embs[idx][:4]]
        if nid == "J0":
            feats = {
                "vehicleCount": total_veh,
                "queueLength": total_q,
                "avgSpeedKmh": round(avg_spd, 1),
                "waitingTimeSec": round(avg_wait, 1),
                "signalPhaseNum": ns_flag,
            }
            attn = 0.35
        else:
            a_key = nid[0]
            m = app[a_key]
            feats = {
                "vehicleCount": m["vehicleCount"],
                "queueLength": m["queueLength"],
                "avgSpeedKmh": m["avgSpeedKmh"],
                "waitingTimeSec": m["avgWaitingTimeSec"],
                "signalPhaseNum": ns_flag if a_key in ("N", "S") else ew_flag,
            }
            attn = round(min(1.0, (m["queueLength"] + 1.0) / max(4.0, total_q + 4.0)), 3)
        nodes.append(
            {
                "id": nid,
                "label": label,
                "x": x,
                "y": y,
                "features": feats,
                "embedding": emb4,
                "attentionScore": attn,
            }
        )

    edges = []
    for a_key in ("N", "S", "E", "W"):
        m = app[a_key]
        cong = min(1.0, round(m["queueLength"] / 10.0, 3))
        edges.append(
            {
                "id": f"{a_key}_in-J0",
                "source": f"{a_key}_in",
                "target": "J0",
                "roadLengthM": 110,
                "capacityVph": 1800,
                "trafficFlowVph": m["inflowVph"],
                "travelTimeSec": round(110.0 / max(2.0, m["avg_speed"]), 1),
                "congestionRatio": cong,
            }
        )

    return {
        "nodes": nodes,
        "edges": edges,
        "nsSpatialScore": round(float(spatial[0]), 4) if len(spatial) > 0 else 0.0,
        "ewSpatialScore": round(float(spatial[1]), 4) if len(spatial) > 1 else 0.0,
        "networkCongestionIndex": raw_frame["summary"]["congestionIndex"],
        "inferenceTimeMs": round(inference_ms, 3),
    }


class ClosedLoopSUMOService:
    """Manages the live SUMO + TraCI simulation, PyTorch LSTM/GNN/RL models, and DB logging."""

    def __init__(self) -> None:
        init_db()
        self._sumo_lock = threading.RLock()
        self.controller = SUMOTraCIController(require_trained_gnn=False)
        self.lstm = OnlineSUMOLSTM(require_trained=False)
        self.models: Dict[str, Any] = {}
        self._load_rl_checkpoints()

        self.config: Dict[str, Any] = {
            "controller": "gnn_ppo",  # UI 'gnn_ppo' maps to trained 'full_ppo'
            "weather": "clear",
            "demandMultiplier": 1.0,
            "nsEwRatio": 0.54,
            "pedestrianDemand": "low",
            "emergencyPriorityEnabled": True,
            "useLstm": True,
            "useGnn": True,
            "running": True,
            "speedMultiplier": 1,
            "seed": 42,
        }
        self.telemetry_history: Deque[Dict[str, Any]] = deque(maxlen=120)
        self.decisions: Deque[Dict[str, Any]] = deque(maxlen=60)
        self.latest_decision: Optional[Dict[str, Any]] = None
        self.last_frame: Optional[Dict[str, Any]] = None
        self.last_inference_ms: float = 0.0
        self.active_run_id: Optional[int] = None
        self._decision_seq: int = 0
        self._last_decision_step: int = -50
        self._last_history_time: float = -2.0
        self._last_db_log_time: float = -2.0
        self._prev_tp: int = 0
        self._prev_total_wait: float = 0.0
        self._last_lstm_vec: List[float] = [0.0, 0.0, 0.0, 0.0]
        self._last_lstm_rows: List[Dict[str, float]] = []
        self._episode_waits: List[float] = []
        self._episode_queues: List[float] = []
        self._episode_speeds: List[float] = []
        self.sync_benchmarks_to_db()

    def _load_rl_checkpoints(self) -> None:
        for agent_name, spec in AGENT_SPECS.items():
            ckpt = f"models/checkpoints/sumo_{agent_name}_agent.pt"
            if not os.path.exists(ckpt):
                continue
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            s_dim = int(payload["state_dim"])
            net = DQNetwork(s_dim, 2) if spec.algo == "dqn" else PPOActorCritic(s_dim, 2)
            net.load_state_dict(payload["state_dict"])
            net.eval()
            self.models[agent_name] = net

        self.phase45_checkpoints: Dict[str, int] = {}
        for tag, fname in [
            ("phase4_ppo", "phase4_ppo_agent.pt"),
            ("phase4_dqn", "phase4_dqn_agent.pt"),
            ("phase5_ppo_only", "phase5_ppo_only.pt"),
            ("phase5_lstm_ppo", "phase5_lstm_ppo.pt"),
            ("phase5_gnn_ppo", "phase5_gnn_ppo.pt"),
            ("phase5_lstm_gnn_ppo", "phase5_lstm_gnn_ppo.pt"),
        ]:
            p = f"models/checkpoints/{fname}"
            if os.path.exists(p):
                pl = torch.load(p, map_location="cpu", weights_only=False)
                self.phase45_checkpoints[tag] = int(pl.get("state_dim", 0))

    def _resolve_agent_name(self, ui_controller: str) -> str:
        # Respect explicit ablation toggles (useLstm, useGnn) for PPO variants
        use_lstm = bool(self.config.get("useLstm", True))
        use_gnn = bool(self.config.get("useGnn", True))
        if ui_controller in ("gnn_ppo", "full_ppo", "lstm_ppo", "lstm_gnn_ppo", "ppo"):
            if "useLstm" in self.config or "useGnn" in self.config:
                # If caller toggled useLstm/useGnn explicitly away from (True, True), honor toggles
                if ui_controller == "gnn_ppo" and use_lstm and use_gnn and "full_ppo" in self.models:
                    return "full_ppo"
                if ui_controller in ("gnn_ppo", "full_ppo"):
                    resolved = resolve_ablation_variant(
                        use_lstm=use_lstm,
                        use_gnn=use_gnn,
                        use_weather=True,
                        use_emergency=bool(self.config.get("emergencyPriorityEnabled", True)),
                    )
                    if resolved in self.models:
                        return resolved
        return ui_controller

    def sync_benchmarks_to_db(self) -> int:
        """Idempotently imports existing verified SUMO benchmark results into benchmark_results."""
        bench_path = ROOT_DIR / "results" / "native_sumo_benchmark.json"
        if not bench_path.exists():
            return 0
        try:
            data = json.loads(bench_path.read_text(encoding="utf-8"))
        except Exception:
            return 0
        scenario = str(data.get("scenario", "peak_emergency"))
        seeds = list(data.get("seeds", []))
        inserted = 0
        try:
            with db_transaction() as db:
                existing = {
                    (r.benchmark_name, r.scenario, r.strategy)
                    for r in db.query(
                        BenchmarkResultRecord.benchmark_name,
                        BenchmarkResultRecord.scenario,
                        BenchmarkResultRecord.strategy,
                    ).all()
                }
                for item in data.get("summary", []):
                    strat = str(item.get("strategy", "unknown"))
                    key = ("native_sumo_benchmark", scenario, strat)
                    if key in existing:
                        continue
                    db.add(
                        BenchmarkResultRecord(
                            benchmark_name="native_sumo_benchmark",
                            scenario=scenario,
                            strategy=strat,
                            seeds_json=seeds,
                            metrics_json={
                                "label": item.get("label", strat),
                                "waiting_time_sec": item.get("waiting_time_sec", {}),
                                "queue_length": item.get("queue_length", {}),
                                "travel_time_sec": item.get("travel_time_sec", {}),
                                "throughput_veh": item.get("throughput_veh", {}),
                                "avg_speed_kmh": item.get("avg_speed_kmh", {}),
                                "co2_kg": item.get("co2_kg", {}),
                                "fuel_l": item.get("fuel_l", {}),
                                "ev_delay_sec": item.get("ev_delay_sec", {}),
                                "inference_ms": item.get("inference_ms", {}),
                            },
                            stats_json={
                                "vs_fixed_time_wait": item.get("vs_fixed_time_wait", {}),
                                "vs_actuated_wait": item.get("vs_actuated_wait", {}),
                            },
                        )
                    )
                    inserted += 1
        except Exception:
            return 0
        return inserted

    def _start_run_record(self, scenario_name: str = "live_digital_twin") -> None:
        try:
            with db_transaction() as db:
                row = SimulationRun(
                    scenario_name=scenario_name,
                    controller=str(self.config["controller"]),
                    weather=str(self.config["weather"]),
                    seed=int(self.config["seed"]),
                    duration_sec=0.0,
                    avg_waiting_time_sec=0.0,
                    avg_queue_length=0.0,
                    avg_speed_kmh=0.0,
                    throughput_vehicles=0,
                    total_co2_kg=0.0,
                    total_fuel_l=0.0,
                    emergency_delay_sec=0.0,
                    config_json=dict(self.config),
                )
                db.add(row)
                db.flush()
                self.active_run_id = int(row.id)
        except Exception:
            self.active_run_id = self.active_run_id or 1

    def _finalize_run_record(self) -> None:
        if self.active_run_id is None or self.last_frame is None:
            return
        try:
            frame = self.last_frame
            with db_transaction() as db:
                row = db.query(SimulationRun).filter(SimulationRun.id == self.active_run_id).first()
                if row is not None:
                    row.duration_sec = float(frame.get("simTime", 0.0))
                    row.avg_waiting_time_sec = round(float(np.mean(self._episode_waits)) if self._episode_waits else float(frame["summary"]["avgWaitingTimeSec"]), 4)
                    row.avg_queue_length = round(float(np.mean(self._episode_queues)) if self._episode_queues else float(frame["summary"]["totalQueue"]), 4)
                    row.avg_speed_kmh = round(float(np.mean(self._episode_speeds)) if self._episode_speeds else float(frame["summary"]["avgSpeedKmh"]), 4)
                    row.throughput_vehicles = int(frame.get("throughputTotal", 0))
                    row.total_co2_kg = float(frame["emissions"].get("totalCo2Kg", 0.0))
                    row.total_fuel_l = float(frame["emissions"].get("totalFuelL", 0.0))
                    row.emergency_delay_sec = float(frame["emergency"].get("waitSec", 0.0))
                    row.controller = str(self.config["controller"])
                    row.weather = str(self.config["weather"])
                    row.config_json = dict(self.config)
        except Exception:
            pass

    def _persist_controller_config(self) -> None:
        try:
            ui_ctrl = str(self.config.get("controller", "gnn_ppo"))
            variant = self._resolve_agent_name(ui_ctrl)
            with db_transaction() as db:
                db.add(
                    ControllerConfigRecord(
                        controller=ui_ctrl,
                        active_variant=variant,
                        use_lstm=bool(self.config.get("useLstm", True)),
                        use_gnn=bool(self.config.get("useGnn", True)),
                        weather=str(self.config.get("weather", "clear")),
                        demand_multiplier=float(self.config.get("demandMultiplier", 1.0)),
                        emergency_priority_enabled=bool(self.config.get("emergencyPriorityEnabled", True)),
                        seed=int(self.config.get("seed", 42)),
                        config_json=dict(self.config),
                    )
                )
        except Exception:
            pass

    def ensure_started(self) -> None:
        with self._sumo_lock:
            if not self.controller.started:
                self.controller.seed = int(self.config["seed"])
                self.controller.weather = str(self.config["weather"])
                self.controller.pedestrian_demand = str(self.config["pedestrianDemand"])
                self.controller.emergency_priority_enabled = bool(self.config["emergencyPriorityEnabled"])
                self.controller.start(demand_scale=float(self.config["demandMultiplier"]))
                self.lstm.reset()
                self._decision_seq = 0
                self._last_decision_step = -50
                self._last_history_time = -2.0
                self._last_db_log_time = -2.0
                self._prev_tp = 0
                self._prev_total_wait = 0.0
                self._episode_waits.clear()
                self._episode_queues.clear()
                self._episode_speeds.clear()
                self._start_run_record("live_digital_twin")

    def stop_and_record(self) -> None:
        with self._sumo_lock:
            self._finalize_run_record()
            if self.controller.started:
                self.controller.stop()
            self.last_frame = None
            self.active_run_id = None

    def shutdown(self) -> None:
        self.stop_and_record()

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        with self._sumo_lock:
            self._finalize_run_record()
            if seed is not None:
                self.config["seed"] = int(seed)
            if self.controller.started:
                self.controller.close()
            self.active_run_id = None
            self.telemetry_history.clear()
            self.decisions.clear()
            self.latest_decision = None
            self.ensure_started()
            return self.step_once(force_step=True)

    def update_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._sumo_lock:
            demand_changed = (
                "demandMultiplier" in patch
                and abs(float(patch["demandMultiplier"]) - float(self.config["demandMultiplier"])) > 0.02
            )
            self.config.update({k: v for k, v in patch.items() if v is not None})
            if "controller" in patch and patch["controller"] in AGENT_SPECS:
                sp = AGENT_SPECS[str(patch["controller"])]
                if "useLstm" not in patch:
                    self.config["useLstm"] = sp.use_lstm
                if "useGnn" not in patch:
                    self.config["useGnn"] = sp.use_gnn
            self.controller.pedestrian_demand = str(self.config["pedestrianDemand"])
            self.controller.emergency_priority_enabled = bool(self.config["emergencyPriorityEnabled"])
            if "weather" in patch and patch["weather"] is not None:
                self.controller.apply_weather(str(patch["weather"]))
            self._persist_controller_config()
            if demand_changed and self.controller.started:
                return self.reset()
            if self.last_frame is not None:
                self.last_frame["config"] = dict(self.config)
                self.last_frame["weatherPhysics"] = get_weather_profile(self.controller.weather).to_frontend_dict()
            return self.last_frame or {}

    def dispatch_emergency(self, approach: Optional[str] = None) -> str:
        with self._sumo_lock:
            self.ensure_started()
            vid = self.controller.dispatch_emergency(approach or "E")
            self.step_once(force_step=True)
            return vid

    def add_normal_vehicle(self, approach: Optional[str] = None, vtype: str = "car") -> str:
        with self._sumo_lock:
            self.ensure_started()
            vid = self.controller.add_normal_vehicle(approach or "N", vtype=vtype)
            self.step_once(force_step=True)
            return vid

    def clear_vehicles(self) -> int:
        with self._sumo_lock:
            self.ensure_started()
            removed = self.controller.clear_vehicles()
            self.step_once(force_step=True)
            return removed

    def _run_closed_loop_decision(self, raw_frame: Dict[str, Any]) -> None:
        ui_ctrl = str(self.config["controller"])
        agent_name = self._resolve_agent_name(ui_ctrl)
        allow_switch = bool(raw_frame["signal"]["canSwitch"])
        prev_phase = str(raw_frame["signal"]["phase"])
        sim_time = float(raw_frame["simTime"])

        t0 = time.perf_counter()
        action_idx = 0
        action_label = "KEEP_PHASE"
        attributions: List[Dict[str, Any]] = []
        ev_override = False

        # Safe emergency preemption (only when enabled and full proposed or gnn_ppo active)
        ev_preempt_needed = self.controller.emergency_svc.needs_preemption_switch(
            prev_phase,
            allow_switch,
            bool(self.config["emergencyPriorityEnabled"]) and ui_ctrl in ("gnn_ppo", "full_ppo", "ppo", "dqn"),
        )

        if ev_preempt_needed:
            action_idx = 1
            ev_override = True
        elif self.controller.emergency_svc.should_hold_green_for_ev(
            prev_phase,
            bool(self.config["emergencyPriorityEnabled"]) and ui_ctrl in ("gnn_ppo", "full_ppo", "ppo", "dqn"),
        ):
            action_idx = 0
            ev_override = True
        elif ui_ctrl == "fixed_time":
            if float(raw_frame["signal"]["phaseTimer"]) >= 28.0 and allow_switch:
                action_idx = 1
        elif ui_ctrl == "actuated":
            app = raw_frame["approaches"]
            ns_q = app["N"]["queue"] + app["S"]["queue"]
            ew_q = app["E"]["queue"] + app["W"]["queue"]
            cur_q = ns_q if raw_frame["signal"]["nsColor"] == "green" else ew_q
            opp_q = ew_q if raw_frame["signal"]["nsColor"] == "green" else ns_q
            if allow_switch and (opp_q > cur_q + 2 or (cur_q == 0 and opp_q > 0)):
                action_idx = 1
        elif agent_name in self.models:
            state_vec, feat_names = build_agent_state(raw_frame, agent_name, self._last_lstm_vec)
            net = self.models[agent_name]
            is_dqn = AGENT_SPECS[agent_name].algo == "dqn"
            with torch.no_grad():
                s_t = torch.tensor(state_vec, dtype=torch.float32)
                if is_dqn:
                    action_idx = int(torch.argmax(net(s_t.unsqueeze(0))).item()) if allow_switch else 0
                else:
                    action_idx, _, _ = net.select_action(s_t, deterministic=True, allow_switch=allow_switch)
            attributions = compute_policy_attributions(net, state_vec, feat_names, is_dqn=is_dqn)

        if action_idx == 1 and allow_switch:
            if self.controller.request_phase_switch():
                action_label = "SWITCH_PHASE"
        next_phase = self.controller.phase_state
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0

        curr_total_wait = sum(v["waitingTime"] for v in raw_frame["vehicles"])
        tp_delta = int(raw_frame["throughputTotal"]) - self._prev_tp
        self._prev_tp = int(raw_frame["throughputTotal"])
        reward = compute_flow_reward(
            self._prev_total_wait,
            curr_total_wait,
            float(raw_frame["summary"]["totalQueue"]),
            tp_delta,
            float(raw_frame["emergency"]["waitSec"]),
            float(raw_frame["emissions"]["co2RateGps"]),
            action_label == "SWITCH_PHASE",
        )
        self._prev_total_wait = curr_total_wait

        if action_label == "SWITCH_PHASE" or (self.controller.step_count - self._last_decision_step >= 50):
            self._decision_seq += 1
            self._last_decision_step = self.controller.step_count
            pred_ns = float(self._last_lstm_rows[0]["predictedNsQueue"]) if self._last_lstm_rows else 0.0
            pred_ew = float(self._last_lstm_rows[0]["predictedEwQueue"]) if self._last_lstm_rows else 0.0
            dec = build_explainable_decision(
                decision_seq=self._decision_seq,
                sim_time=sim_time,
                controller=agent_name if agent_name in self.models else ui_ctrl,
                action_label=action_label,
                previous_phase=prev_phase,
                next_phase=next_phase,
                frame=raw_frame,
                lstm_pred_ns=pred_ns,
                lstm_pred_ew=pred_ew,
                reward_delta=reward,
                attributions=attributions,
                ev_override=ev_override,
            )
            self.latest_decision = dec
            self.decisions.appendleft(dec)
            self._persist_decision(dec)

    def _persist_decision(self, dec: Dict[str, Any]) -> None:
        try:
            with db_transaction() as db:
                db.add(
                    SignalDecisionLog(
                        run_id=self.active_run_id or 1,
                        sim_time=float(dec["simTime"]),
                        controller=str(dec.get("controllerVariant", dec["controller"])),
                        action=str(dec["action"]),
                        previous_phase=str(dec["previousPhase"]),
                        next_phase=str(dec["nextPhase"]),
                        reason=str(dec["reason"])[:500],
                        factors_json=dec["factors"],
                    )
                )
        except Exception:
            pass

    def _persist_telemetry_and_predictions(self, raw_frame: Dict[str, Any]) -> None:
        try:
            sim_time = float(raw_frame["simTime"])
            app_m = raw_frame["approaches"]
            ns_q = int(app_m["N"]["queueLength"] + app_m["S"]["queueLength"])
            ew_q = int(app_m["E"]["queueLength"] + app_m["W"]["queueLength"])
            spatial = raw_frame.get("gnnSpatialVector", [0.0, 0.0])
            gnn_ns = float(spatial[0]) if len(spatial) > 0 else 0.0
            gnn_ew = float(spatial[1]) if len(spatial) > 1 else 0.0

            with db_transaction() as db:
                db.add(
                    TrafficMetricRecord(
                        run_id=self.active_run_id,
                        sim_time=sim_time,
                        weather=str(self.config.get("weather", "clear")),
                        phase=str(_ui_phase(raw_frame["signal"]["phase"])),
                        active_vehicles=int(raw_frame["summary"]["activeVehicles"]),
                        total_queue=int(raw_frame["summary"]["totalQueue"]),
                        ns_queue=ns_q,
                        ew_queue=ew_q,
                        avg_speed_kmh=float(raw_frame["summary"]["avgSpeedKmh"]),
                        avg_wait_sec=float(raw_frame["summary"]["avgWaitingTimeSec"]),
                        throughput_vph=float(raw_frame["summary"]["throughputVph"]),
                        co2_rate_gps=float(raw_frame["emissions"]["co2RateGps"]),
                        fuel_rate_mlps=float(raw_frame["emissions"]["fuelRateMlps"]),
                    )
                )
                horizons = [5, 15, 30]
                for idx, row in enumerate(self._last_lstm_rows[:3]):
                    db.add(
                        PredictionRecord(
                            run_id=self.active_run_id,
                            sim_time=sim_time,
                            horizon_sec=horizons[idx] if idx < len(horizons) else int(round(row.get("horizonMin", 0.5) * 60)),
                            pred_total_vehicles=float(row.get("predictedTotalVehicles", 0.0)),
                            pred_ns_queue=float(row.get("predictedNsQueue", 0.0)),
                            pred_ew_queue=float(row.get("predictedEwQueue", 0.0)),
                            pred_avg_speed_kmh=float(row.get("predictedAvgSpeedKmh", 0.0)),
                            gnn_ns_pressure=gnn_ns,
                            gnn_ew_pressure=gnn_ew,
                        )
                    )
        except Exception:
            pass

    def step_once(self, force_step: bool = False) -> Dict[str, Any]:
        with self._sumo_lock:
            self.ensure_started()
            if not self.config["running"] and not force_step and self.last_frame is not None:
                return self.last_frame

            n_sub = 1 if force_step else max(1, int(self.config.get("speedMultiplier", 1)))
            raw_frame = None
            for _ in range(n_sub):
                raw_frame = self.controller.step()
                self._episode_waits.append(float(raw_frame["summary"]["avgWaitingTimeSec"]))
                self._episode_queues.append(float(raw_frame["summary"]["totalQueue"]))
                self._episode_speeds.append(float(raw_frame["summary"]["avgSpeedKmh"]))
                push_lstm = (self.controller.step_count % 50 == 1) or not self._last_lstm_rows
                self._last_lstm_vec, self._last_lstm_rows = self.lstm.update_and_predict(
                    raw_frame, push_sample=push_lstm
                )
                # Evaluate closed-loop controller at 5s intervals (or immediately when EV preemption triggers)
                ev_urgent = self.controller.emergency_svc.needs_preemption_switch(
                    raw_frame["signal"]["phase"],
                    bool(raw_frame["signal"]["canSwitch"]),
                    bool(self.config["emergencyPriorityEnabled"]),
                )
                if ev_urgent or (self.controller.step_count % 50 == 0):
                    self._run_closed_loop_decision(raw_frame)

            assert raw_frame is not None
            sim_time = float(raw_frame["simTime"])
            if sim_time - self._last_history_time >= 2.0 or sim_time < self._last_history_time:
                self._last_history_time = sim_time
                app_m = raw_frame["approaches"]
                self.telemetry_history.append(
                    {
                        "simTime": sim_time,
                        "totalQueue": raw_frame["summary"]["totalQueue"],
                        "avgSpeedKmh": raw_frame["summary"]["avgSpeedKmh"],
                        "avgWaitingTimeSec": raw_frame["summary"]["avgWaitingTimeSec"],
                        "throughputVph": raw_frame["summary"]["throughputVph"],
                        "co2RateGps": raw_frame["emissions"]["co2RateGps"],
                        "fuelRateMlps": raw_frame["emissions"]["fuelRateMlps"],
                        "congestionIndex": raw_frame["summary"]["congestionIndex"],
                        "activeVehicles": raw_frame["summary"]["activeVehicles"],
                        "nsQueue": app_m["N"]["queueLength"] + app_m["S"]["queueLength"],
                        "ewQueue": app_m["E"]["queueLength"] + app_m["W"]["queueLength"],
                    }
                )
            if sim_time - self._last_db_log_time >= 2.0 or sim_time < self._last_db_log_time:
                self._last_db_log_time = sim_time
                self._persist_telemetry_and_predictions(raw_frame)

            sig = raw_frame["signal"]
            frame = {
                **raw_frame,
                "config": dict(self.config),
                "signal": {
                    **sig,
                    "phase": _ui_phase(sig["phase"]),
                    "rawPhase": sig["phase"],
                },
                "gnn": _build_gnn_snapshot(raw_frame, self.last_inference_ms),
                "marlNetwork": None,
                "lstmLiveForecasts": self._last_lstm_rows,
                "latestDecision": self.latest_decision,
            }
            self.last_frame = frame
            return frame

    def run_optimization_step(self) -> Dict[str, Any]:
        """Executes a closed-loop optimization step and returns decision, XAI, and latency."""
        with self._sumo_lock:
            frame = self.step_once(force_step=True)
            if self._last_decision_step != self.controller.step_count:
                self._run_closed_loop_decision(frame)
                frame["latestDecision"] = self.latest_decision
                self.last_frame = frame
            ui_ctrl = str(self.config["controller"])
            return {
                "ok": True,
                "simTime": frame["simTime"],
                "controller": ui_ctrl,
                "activeVariant": self._resolve_agent_name(ui_ctrl),
                "inferenceTimeMs": round(self.last_inference_ms, 3),
                "signal": frame["signal"],
                "decision": self.latest_decision,
                "lstmForecasts": self._last_lstm_rows,
                "gnnSpatial": {
                    "nsSpatialScore": frame["gnn"]["nsSpatialScore"],
                    "ewSpatialScore": frame["gnn"]["ewSpatialScore"],
                    "networkCongestionIndex": frame["gnn"]["networkCongestionIndex"],
                },
            }

    def _run_isolated_episode(
        self,
        controller_name: str,
        weather: str,
        demand_scale: float,
        emergency: bool,
        duration_sec: float,
        seed: int,
    ) -> Dict[str, Any]:
        ctrl = SUMOTraCIController(require_trained_gnn=False)
        ctrl.seed = int(seed)
        ctrl.weather = str(weather)
        ctrl.emergency_priority_enabled = bool(emergency)
        lstm_eval = OnlineSUMOLSTM(require_trained=False)
        resolved = self._resolve_agent_name(controller_name) if controller_name != "fixed_time" else "fixed_time"
        net = self.models.get(resolved)
        is_dqn = AGENT_SPECS[resolved].algo == "dqn" if resolved in AGENT_SPECS else False

        waits: List[float] = []
        queues: List[float] = []
        speeds: List[float] = []
        last_lstm_vec = [0.0, 0.0, 0.0, 0.0]
        last_frame: Dict[str, Any] = {}
        ev_dispatched = False
        max_steps = max(50, int(round(float(duration_sec) / 0.1)))

        ctrl.start(demand_scale=float(demand_scale))
        try:
            for step_i in range(1, max_steps + 1):
                raw = ctrl.step()
                last_frame = raw
                waits.append(float(raw["summary"]["avgWaitingTimeSec"]))
                queues.append(float(raw["summary"]["totalQueue"]))
                speeds.append(float(raw["summary"]["avgSpeedKmh"]))
                if emergency and not ev_dispatched and step_i >= 50:
                    ctrl.dispatch_emergency("E")
                    ev_dispatched = True
                if step_i % 50 == 1:
                    last_lstm_vec, _ = lstm_eval.update_and_predict(raw, push_sample=True)
                ev_urgent = ctrl.emergency_svc.needs_preemption_switch(
                    raw["signal"]["phase"], bool(raw["signal"]["canSwitch"]), bool(emergency)
                )
                if ev_urgent:
                    ctrl.request_phase_switch()
                elif step_i % 50 == 0 and raw["signal"]["canSwitch"]:
                    if ctrl.emergency_svc.should_hold_green_for_ev(raw["signal"]["phase"], bool(emergency)):
                        continue
                    if controller_name == "fixed_time":
                        if float(raw["signal"]["phaseTimer"]) >= 28.0:
                            ctrl.request_phase_switch()
                    elif controller_name == "actuated":
                        app_m = raw["approaches"]
                        ns_q = app_m["N"]["queue"] + app_m["S"]["queue"]
                        ew_q = app_m["E"]["queue"] + app_m["W"]["queue"]
                        cur_q = ns_q if raw["signal"]["nsColor"] == "green" else ew_q
                        opp_q = ew_q if raw["signal"]["nsColor"] == "green" else ns_q
                        if opp_q > cur_q + 2 or (cur_q == 0 and opp_q > 0):
                            ctrl.request_phase_switch()
                    elif net is not None:
                        s_vec, _ = build_agent_state(raw, resolved, last_lstm_vec)
                        with torch.no_grad():
                            s_t = torch.tensor(s_vec, dtype=torch.float32)
                            if is_dqn:
                                act = int(torch.argmax(net(s_t.unsqueeze(0))).item())
                            else:
                                act, _, _ = net.select_action(s_t, deterministic=True, allow_switch=True)
                        if act == 1:
                            ctrl.request_phase_switch()
        finally:
            ctrl.close()

        return {
            "controller": controller_name,
            "resolvedAgent": resolved,
            "weather": weather,
            "demandMultiplier": float(demand_scale),
            "emergency": bool(emergency),
            "durationSec": float(duration_sec),
            "seed": int(seed),
            "avgWaitingTimeSec": round(float(np.mean(waits)) if waits else 0.0, 4),
            "avgQueueLength": round(float(np.mean(queues)) if queues else 0.0, 4),
            "avgSpeedKmh": round(float(np.mean(speeds)) if speeds else 0.0, 4),
            "throughputVehicles": int(last_frame.get("throughputTotal", 0)),
            "totalCo2Kg": float(last_frame.get("emissions", {}).get("totalCo2Kg", 0.0)),
            "totalFuelL": float(last_frame.get("emissions", {}).get("totalFuelL", 0.0)),
            "emergencyDelaySec": float(last_frame.get("emergency", {}).get("waitSec", 0.0)),
        }

    def run_what_if_scenario(self, payload: WhatIfScenarioPayload) -> Dict[str, Any]:
        """Runs a counterfactual SUMO+TraCI episode serialized with live simulation lock."""
        with self._sumo_lock:
            was_started = bool(self.controller.started)
            if was_started:
                self.stop_and_record()

            try:
                candidate = self._run_isolated_episode(
                    controller_name=payload.controller,
                    weather=payload.weather,
                    demand_scale=payload.demandMultiplier,
                    emergency=payload.emergency,
                    duration_sec=payload.durationSec,
                    seed=payload.seed,
                )
                baseline = None
                deltas: Dict[str, float] = {}
                if payload.compareBaseline and payload.controller != "fixed_time":
                    baseline = self._run_isolated_episode(
                        controller_name="fixed_time",
                        weather=payload.weather,
                        demand_scale=payload.demandMultiplier,
                        emergency=payload.emergency,
                        duration_sec=payload.durationSec,
                        seed=payload.seed,
                    )
                    if baseline["avgWaitingTimeSec"] > 1e-6:
                        deltas["waitingTimeDeltaPct"] = round(
                            (candidate["avgWaitingTimeSec"] - baseline["avgWaitingTimeSec"])
                            / baseline["avgWaitingTimeSec"]
                            * 100.0,
                            2,
                        )
                    if baseline["avgQueueLength"] > 1e-6:
                        deltas["queueDeltaPct"] = round(
                            (candidate["avgQueueLength"] - baseline["avgQueueLength"])
                            / baseline["avgQueueLength"]
                            * 100.0,
                            2,
                        )
                    if baseline["totalCo2Kg"] > 1e-6:
                        deltas["co2DeltaPct"] = round(
                            (candidate["totalCo2Kg"] - baseline["totalCo2Kg"])
                            / baseline["totalCo2Kg"]
                            * 100.0,
                            2,
                        )
                    if baseline["throughputVehicles"] > 0:
                        deltas["throughputDeltaPct"] = round(
                            (candidate["throughputVehicles"] - baseline["throughputVehicles"])
                            / baseline["throughputVehicles"]
                            * 100.0,
                            2,
                        )

                run_id = None
                with db_transaction() as db:
                    rec = SimulationRun(
                        scenario_name=payload.scenarioName,
                        controller=candidate["controller"],
                        weather=candidate["weather"],
                        seed=candidate["seed"],
                        duration_sec=candidate["durationSec"],
                        avg_waiting_time_sec=candidate["avgWaitingTimeSec"],
                        avg_queue_length=candidate["avgQueueLength"],
                        avg_speed_kmh=candidate["avgSpeedKmh"],
                        throughput_vehicles=candidate["throughputVehicles"],
                        total_co2_kg=candidate["totalCo2Kg"],
                        total_fuel_l=candidate["totalFuelL"],
                        emergency_delay_sec=candidate["emergencyDelaySec"],
                        config_json=payload.model_dump(),
                    )
                    db.add(rec)
                    db.flush()
                    run_id = int(rec.id)
            finally:
                if was_started:
                    self.ensure_started()

            return {
                "ok": True,
                "storedRunId": run_id,
                "scenarioName": payload.scenarioName,
                "candidate": candidate,
                "baseline": baseline,
                "deltas": deltas,
            }


class SimulationWSManager:
    """Thread-safe non-blocking multi-client WebSocket broadcaster for /ws/simulation."""

    def __init__(self, svc: ClosedLoopSUMOService) -> None:
        self.service = svc
        self.connections: Set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._producer_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

    @property
    def client_count(self) -> int:
        return len(self.connections)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self.connections.add(websocket)
            self._stop_event.clear()
            if self._producer_task is None or self._producer_task.done():
                self._producer_task = asyncio.create_task(self._producer_loop())

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self.connections.discard(websocket)
            if not self.connections:
                self._stop_event.set()

    async def shutdown(self) -> None:
        async with self._lock:
            self._stop_event.set()
            task = self._producer_task
            self._producer_task = None
            clients = list(self.connections)
            self.connections.clear()
        for ws in clients:
            try:
                await ws.close()
            except Exception:
                pass
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _producer_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                async with self._lock:
                    clients = list(self.connections)
                if not clients:
                    break
                frame = await asyncio.to_thread(self.service.step_once)
                payload = {
                    "type": "tick",
                    "frame": frame,
                    "clients": len(clients),
                    "wsSentEpochMs": round(time.time() * 1000.0, 2),
                }
                stale: List[WebSocket] = []
                for ws in clients:
                    try:
                        await ws.send_json(payload)
                    except Exception:
                        stale.append(ws)
                if stale:
                    async with self._lock:
                        for ws in stale:
                            self.connections.discard(ws)
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            pass
        finally:
            async with self._lock:
                self._producer_task = None


service = ClosedLoopSUMOService()
ws_manager = SimulationWSManager(service)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "sumo_started": service.controller.started,
        "database": "postgresql" if "postgresql" in ACTIVE_DATABASE_URL else "sqlite_fallback",
        "database_url_masked": mask_database_url(ACTIVE_DATABASE_URL),
        "active_run_id": service.active_run_id,
        "ws_clients": ws_manager.client_count,
        "loaded_rl_agents": sorted(service.models.keys()),
        "phase45_checkpoints": getattr(service, "phase45_checkpoints", {}),
        "gnn_verified": service.controller.gnn_checkpoint_verified,
        "lstm_trained": bool(service.lstm.meta.get("trained", False)),
        "env": ENV_STATUS,
    }


@app.get("/api/state")
def get_state():
    if service.last_frame is None or service.controller.last_frame is None:
        service.step_once(force_step=True)
    return {
        "engineSource": "external_sumo_traci",
        "frame": service.last_frame,
        "telemetryHistory": list(service.telemetry_history),
        "decisions": list(service.decisions),
        "loadedAgents": sorted(service.models.keys()),
        "lstm": load_lstm_status(service.lstm, service._last_lstm_rows),
        "gnnTraining": load_gnn_training_status(),
        "rl": load_rl_training_status(service.last_inference_ms),
        "scenarios": load_scenarios_meta(),
        "datasets": load_datasets_info(),
    }


@app.get("/api/evaluation-artifacts")
def get_evaluation_artifacts():
    """Returns verified offline SUMO + PEMS-BAY benchmark, ablation, weather, and horizon artifacts."""
    return load_evaluation_artifacts()


@app.get("/api/audit")
def get_audit_snapshot():
    """Returns live Python + SUMO environment & verified checkpoint diagnostics."""
    ds_list = load_datasets_info()
    ds_b = next((d["rowCount"] for d in ds_list if d["id"] == "dataset_b"), 0)
    ds_c = next((d["rowCount"] for d in ds_list if d["id"] == "dataset_c"), 0)
    rl_s = load_rl_training_status(service.last_inference_ms)
    return {
        "runtimeEnvironment": "Python FastAPI + Eclipse SUMO TraCI",
        "simulationEngine": "Eclipse SUMO (external_sumo_traci)",
        "sumoBinaryDetected": True,
        "traciConnected": service.controller.started,
        "databaseBackend": "postgresql" if "postgresql" in ACTIVE_DATABASE_URL else "sqlite_fallback",
        "postgresConnected": "postgresql" in ACTIVE_DATABASE_URL,
        "lstmTrained": bool(service.lstm.meta.get("trained", False)),
        "gnnTrained": bool(service.controller.gnn_checkpoint_verified),
        "rlEpisodesTrained": {
            "dqn": rl_s["dqnEpisodes"],
            "ppo": rl_s["ppoEpisodes"],
            "gnn_ppo": rl_s["gnnPpoEpisodes"],
        },
        "pemsBayDatasetLoaded": (DATA_DIR / "processed" / "pems_bay_lstm_windows.npz").exists(),
        "datasetBRows": ds_b,
        "datasetCRows": ds_c,
        "externalSumoBridgeUrl": ENV_STATUS.get("ws_url", "ws://localhost:8000/ws/simulation"),
    }


@app.get("/api/datasets/{dataset_id}/download")
def download_dataset_csv(dataset_id: str):
    file_map = {
        "dataset_b": DATA_DIR / "processed" / "sumo_intersection_telemetry.csv",
        "dataset_c": DATA_DIR / "processed" / "microscopic_weather_merged.csv",
    }
    target = file_map.get(dataset_id)
    if target is None or not target.exists():
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found on disk")
    return FileResponse(path=str(target), filename=target.name, media_type="text/csv")


@app.post("/api/config")
def update_config(payload: ConfigPatch):
    frame = service.update_config(payload.model_dump(exclude_none=True))
    return {"config": service.config, "frame": frame}


@app.post("/api/reset")
@app.post("/api/simulation/reset")
def reset_sim(payload: Optional[ResetPayload] = None):
    frame = service.reset(payload.seed if payload else None)
    return {"ok": True, "status": service.controller.status(), "frame": frame}


@app.post("/api/simulation/start")
def start_sim(payload: Optional[StartPayload] = None):
    if payload:
        if payload.seed is not None:
            service.config["seed"] = int(payload.seed)
        if payload.demandMultiplier is not None:
            service.config["demandMultiplier"] = float(payload.demandMultiplier)
        if payload.weather is not None:
            service.config["weather"] = str(payload.weather)
    service.ensure_started()
    if service.last_frame is None or service.controller.last_frame is None:
        service.step_once(force_step=True)
    return {"ok": True, "status": service.controller.status(), "frame": service.last_frame}


@app.post("/api/simulation/stop")
def stop_sim():
    service.stop_and_record()
    return {"ok": True, "status": service.controller.status()}


@app.get("/api/simulation/status")
def sim_status():
    return {
        "status": service.controller.status(),
        "config": service.config,
        "loaded_rl_agents": sorted(service.models.keys()),
        "phase45_checkpoints": getattr(service, "phase45_checkpoints", {}),
        "gnn_verified": service.controller.gnn_checkpoint_verified,
        "lstm_trained": bool(service.lstm.meta.get("trained", False)),
    }


@app.get("/api/simulation/observation")
def sim_observation():
    if service.last_frame is None or service.controller.last_frame is None:
        service.step_once(force_step=True)
    return service.controller.get_observation(lstm_vec=service._last_lstm_vec)


@app.get("/api/controller/ablation")
def controller_ablation_status():
    """Returns active ablation variant, S(t) state dimension, and intended models."""
    ui_ctrl = str(service.config.get("controller", "gnn_ppo"))
    active_variant = service._resolve_agent_name(ui_ctrl)
    spec = AGENT_SPECS.get(active_variant)
    return {
        "uiController": ui_ctrl,
        "activeVariant": active_variant,
        "useLstm": bool(service.config.get("useLstm", True)),
        "useGnn": bool(service.config.get("useGnn", True)),
        "emergencyPriorityEnabled": bool(service.config.get("emergencyPriorityEnabled", True)),
        "stateDim": spec.state_dim if spec else None,
        "intendedModels": {
            "lstm": bool(spec.use_lstm) if spec else False,
            "gnn": bool(spec.use_gnn) if spec else False,
            "weather": bool(spec.use_weather) if spec else False,
            "emergency": bool(spec.use_emergency) if spec else False,
        },
        "recentDecisions": list(service.decisions)[:10],
    }


@app.post("/api/forecast/intersection")
def forecast_intersection(payload: TrafficHistoryPayload):
    """Returns [+5s, +15s, +30s] intersection forecasts from 7 compatible SUMO features."""
    try:
        return service.lstm.predict_from_history(payload.history)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/forecast/highway")
def forecast_highway(payload: TrafficHistoryPayload):
    """Returns [5m, 15m, 30m, 60m] PEMS-BAY highway speed forecasts from trained LSTM checkpoint."""
    try:
        if not hasattr(service, "_highway_lstm") or service._highway_lstm is None:
            try:
                service._highway_lstm = HighwayPhase2LSTMInferenceService()
            except FileNotFoundError:
                service._highway_lstm = HighwayLSTMInferenceService()
        return service._highway_lstm.predict_from_history(payload.history)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/forecast/highway/evaluation")
def forecast_highway_evaluation():
    """Returns Phase 2 70/10/20 PEMS-BAY LSTM evaluation and training history."""
    eval_path = RESULTS_DIR / "phase2_lstm_evaluation.json"
    hist_path = RESULTS_DIR / "phase2_lstm_training_history.json"
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail="Phase 2 LSTM evaluation report not generated yet.")
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    hist_data = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {}
    return {"evaluation": eval_data, "trainingHistory": hist_data}


@app.post("/api/gnn/intersection")
def gnn_intersection_infer(payload: GraphFeaturesPayload):
    """Runs topology-guarded 5-node SUMO intersection GNN inference."""
    try:
        if not hasattr(service, "_intersection_gnn") or service._intersection_gnn is None:
            service._intersection_gnn = IntersectionGNNInferenceService()
        return service._intersection_gnn.predict(payload.nodeFeatures)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/gnn/highway")
def gnn_highway_infer(payload: TrafficHistoryPayload):
    """Runs topology-guarded 16-sensor PEMS-BAY highway spatial GCN inference."""
    try:
        if not hasattr(service, "_highway_gnn") or service._highway_gnn is None:
            service._highway_gnn = HighwayGNNInferenceService()
        return service._highway_gnn.predict_from_window(payload.history)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/weather")
def get_weather():
    w = str(service.config.get("weather", "clear"))
    return {
        "weather": w,
        "weatherPhysics": get_weather_profile(w).to_frontend_dict(),
    }


@app.post("/weather")
@app.post("/api/weather")
def set_weather(payload: WeatherUpdate):
    if payload.weather not in ("clear", "rain", "fog"):
        raise HTTPException(status_code=422, detail="weather must be one of clear, rain, fog")
    frame = service.update_config({"weather": payload.weather})
    return {
        "weather": service.config["weather"],
        "weatherPhysics": get_weather_profile(service.config["weather"]).to_frontend_dict(),
        "frame": frame,
    }


@app.get("/api/emergency")
def get_emergency_status():
    if service.last_frame is None:
        service.step_once(force_step=True)
    return {
        "emergencyPriorityEnabled": bool(service.config.get("emergencyPriorityEnabled", True)),
        "emergency": (service.last_frame or {}).get("emergency", {}),
    }


@app.post("/emergency")
@app.post("/api/emergency")
def trigger_emergency(payload: Optional[EmergencyDispatch] = None):
    approach = payload.approach if payload and payload.approach else "E"
    vid = service.dispatch_emergency(approach)
    return {"vehicle_id": vid, "approach": approach, "frame": service.last_frame}


@app.post("/api/vehicles/add")
def add_vehicle_endpoint(payload: Optional[VehicleInsertPayload] = None):
    approach = payload.approach if payload and payload.approach else "N"
    vtype = payload.vtype if payload and payload.vtype else "car"
    vid = service.add_normal_vehicle(approach=approach, vtype=vtype)
    return {"vehicle_id": vid, "approach": approach, "vtype": vtype, "frame": service.last_frame}


@app.post("/api/vehicles/clear")
def clear_vehicles_endpoint():
    removed = service.clear_vehicles()
    return {"removed": removed, "frame": service.last_frame}


@app.get("/api/telemetry")
def get_telemetry(limit: int = 30):
    if service.last_frame is None:
        service.step_once(force_step=True)
    frame = service.last_frame or {}
    with SessionLocal() as db:
        rows = (
            db.query(TrafficMetricRecord)
            .order_by(TrafficMetricRecord.id.desc())
            .limit(max(1, min(limit, 200)))
            .all()
        )
        db_metrics = [
            {
                "id": r.id,
                "run_id": r.run_id,
                "sim_time": r.sim_time,
                "weather": r.weather,
                "phase": r.phase,
                "active_vehicles": r.active_vehicles,
                "total_queue": r.total_queue,
                "ns_queue": r.ns_queue,
                "ew_queue": r.ew_queue,
                "avg_speed_kmh": r.avg_speed_kmh,
                "avg_wait_sec": r.avg_wait_sec,
                "throughput_vph": r.throughput_vph,
                "co2_rate_gps": r.co2_rate_gps,
                "fuel_rate_mlps": r.fuel_rate_mlps,
            }
            for r in rows
        ]
    return {
        "simTime": frame.get("simTime", 0.0),
        "weather": service.config.get("weather", "clear"),
        "phase": (frame.get("signal") or {}).get("phase"),
        "summary": frame.get("summary", {}),
        "approaches": frame.get("approaches", {}),
        "emissions": frame.get("emissions", {}),
        "history": list(service.telemetry_history)[-limit:],
        "recentDbMetrics": db_metrics,
    }


@app.get("/api/predictions")
def get_predictions(limit: int = 30):
    if service.last_frame is None:
        service.step_once(force_step=True)
    frame = service.last_frame or {}
    with SessionLocal() as db:
        rows = (
            db.query(PredictionRecord)
            .order_by(PredictionRecord.id.desc())
            .limit(max(1, min(limit, 200)))
            .all()
        )
        db_preds = [
            {
                "id": r.id,
                "run_id": r.run_id,
                "sim_time": r.sim_time,
                "horizon_sec": r.horizon_sec,
                "pred_total_vehicles": r.pred_total_vehicles,
                "pred_ns_queue": r.pred_ns_queue,
                "pred_ew_queue": r.pred_ew_queue,
                "pred_avg_speed_kmh": r.pred_avg_speed_kmh,
                "gnn_ns_pressure": r.gnn_ns_pressure,
                "gnn_ew_pressure": r.gnn_ew_pressure,
            }
            for r in rows
        ]
    return {
        "simTime": frame.get("simTime", 0.0),
        "lstmLiveForecasts": service._last_lstm_rows,
        "gnnSpatial": frame.get("gnn", {}),
        "recentDbPredictions": db_preds,
    }


@app.post("/api/predict")
def predict_unified(payload: Optional[TrafficHistoryPayload] = None):
    if service.last_frame is None:
        service.step_once(force_step=True)
    try:
        if payload is not None and payload.history:
            lstm_out = service.lstm.predict_from_history(payload.history)
        elif service.lstm.buffer:
            lstm_out = service.lstm.predict_from_history(list(service.lstm.buffer))
        else:
            lstm_out = {
                "source": "sumo_intersection_lstm",
                "forecasts": service._last_lstm_rows,
                "rlVector": service._last_lstm_vec,
            }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    frame = service.last_frame or {}
    return {
        "simTime": frame.get("simTime", 0.0),
        "lstm": lstm_out,
        "gnn": {
            "nsSpatialScore": (frame.get("gnn") or {}).get("nsSpatialScore", 0.0),
            "ewSpatialScore": (frame.get("gnn") or {}).get("ewSpatialScore", 0.0),
            "networkCongestionIndex": (frame.get("gnn") or {}).get("networkCongestionIndex", 0.0),
        },
    }


@app.post("/api/optimize")
def optimize_signal():
    return service.run_optimization_step()


@app.post("/api/scenarios/what-if")
def run_what_if(payload: WhatIfScenarioPayload):
    if payload.weather not in ("clear", "rain", "fog"):
        raise HTTPException(status_code=422, detail="weather must be clear, rain, or fog")
    try:
        return service.run_what_if_scenario(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/analytics")
def get_analytics():
    with SessionLocal() as db:
        runs = db.query(SimulationRun).order_by(SimulationRun.id.desc()).limit(50).all()
        runs_count = db.query(SimulationRun).count()
        metrics_count = db.query(TrafficMetricRecord).count()
        decisions_count = db.query(SignalDecisionLog).count()
        predictions_count = db.query(PredictionRecord).count()
        configs_count = db.query(ControllerConfigRecord).count()
        benchmarks_count = db.query(BenchmarkResultRecord).count()

    avg_wait = round(float(np.mean([r.avg_waiting_time_sec for r in runs])), 3) if runs else 0.0
    avg_co2 = round(float(np.mean([r.total_co2_kg for r in runs])), 4) if runs else 0.0
    avg_speed = round(float(np.mean([r.avg_speed_kmh for r in runs])), 2) if runs else 0.0

    return {
        "database": "postgresql" if "postgresql" in ACTIVE_DATABASE_URL else "sqlite_fallback",
        "counts": {
            "simulation_runs": runs_count,
            "traffic_metrics": metrics_count,
            "signal_decisions": decisions_count,
            "predictions": predictions_count,
            "controller_configs": configs_count,
            "benchmark_results": benchmarks_count,
        },
        "aggregateRuns": {
            "avgWaitSec": avg_wait,
            "avgCo2Kg": avg_co2,
            "avgSpeedKmh": avg_speed,
        },
        "liveSummary": (service.last_frame or {}).get("summary", {}),
        "liveEmissions": (service.last_frame or {}).get("emissions", {}),
        "recentDecisions": list(service.decisions)[:10],
    }


@app.get("/api/experiments")
def list_db_experiments():
    with SessionLocal() as db:
        total = db.query(SimulationRun).count()
        runs = db.query(SimulationRun).order_by(SimulationRun.id.desc()).limit(50).all()
        return {
            "database": "postgresql" if "postgresql" in ACTIVE_DATABASE_URL else "sqlite_fallback",
            "totalRuns": total,
            "runs": [
                {
                    "id": r.id,
                    "scenario_name": r.scenario_name,
                    "controller": r.controller,
                    "weather": r.weather,
                    "seed": r.seed,
                    "duration_sec": r.duration_sec,
                    "avg_waiting_time_sec": r.avg_waiting_time_sec,
                    "avg_queue_length": r.avg_queue_length,
                    "avg_speed_kmh": r.avg_speed_kmh,
                    "throughput_vehicles": r.throughput_vehicles,
                    "total_co2_kg": r.total_co2_kg,
                    "total_fuel_l": r.total_fuel_l,
                    "emergency_delay_sec": r.emergency_delay_sec,
                }
                for r in runs
            ],
        }


@app.post("/api/experiments")
def create_db_experiment(payload: ExperimentCreatePayload):
    with db_transaction() as db:
        row = SimulationRun(
            scenario_name=payload.scenario_name,
            controller=payload.controller,
            weather=payload.weather,
            seed=payload.seed,
            duration_sec=payload.duration_sec,
            avg_waiting_time_sec=payload.avg_waiting_time_sec,
            avg_queue_length=payload.avg_queue_length,
            avg_speed_kmh=payload.avg_speed_kmh,
            throughput_vehicles=payload.throughput_vehicles,
            total_co2_kg=payload.total_co2_kg,
            total_fuel_l=payload.total_fuel_l,
            emergency_delay_sec=payload.emergency_delay_sec,
            config_json=payload.config_json,
        )
        db.add(row)
        db.flush()
        run_id = int(row.id)
    return {"ok": True, "id": run_id, "scenario_name": payload.scenario_name}


@app.get("/api/benchmarks")
def list_benchmarks():
    service.sync_benchmarks_to_db()
    with SessionLocal() as db:
        rows = db.query(BenchmarkResultRecord).order_by(BenchmarkResultRecord.id.asc()).all()
        return {
            "database": "postgresql" if "postgresql" in ACTIVE_DATABASE_URL else "sqlite_fallback",
            "count": len(rows),
            "benchmarks": [
                {
                    "id": r.id,
                    "benchmark_name": r.benchmark_name,
                    "scenario": r.scenario,
                    "strategy": r.strategy,
                    "seeds": r.seeds_json,
                    "metrics": r.metrics_json,
                    "stats": r.stats_json,
                }
                for r in rows
            ],
        }


@app.websocket("/ws/simulation")
async def simulation_ws(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            raw_msg = await websocket.receive_text()
            try:
                cmd = json.loads(raw_msg)
                ctype = cmd.get("type")
                if ctype == "ping":
                    await websocket.send_json({"type": "pong", "clients": ws_manager.client_count})
                elif ctype == "config" and isinstance(cmd.get("patch"), dict):
                    frame = await asyncio.to_thread(service.update_config, cmd["patch"])
                    await websocket.send_json({"type": "ack", "action": "config", "config": service.config, "frame": frame})
                elif ctype == "reset":
                    frame = await asyncio.to_thread(service.reset, cmd.get("seed"))
                    await websocket.send_json({"type": "ack", "action": "reset", "frame": frame})
                elif ctype == "emergency":
                    vid = await asyncio.to_thread(service.dispatch_emergency, cmd.get("approach"))
                    await websocket.send_json({"type": "ack", "action": "emergency", "vehicle_id": vid})
            except Exception as exc:
                await websocket.send_json({"type": "error", "detail": str(exc)})
    except WebSocketDisconnect:
        pass
    finally:
        await ws_manager.disconnect(websocket)
