"""Real Eclipse SUMO + TraCI closed-loop simulation controller for Windows/local execution.

Enforces:
- Strict native SUMO + TraCI execution (no silent fallback during final experiments).
- Traffic-signal safety state machine:
    NS_GREEN -> NS_YELLOW (3.0s) -> ALL_RED_TO_EW (1.0s) -> EW_GREEN -> EW_YELLOW (3.0s) -> ALL_RED_TO_NS (1.0s)
  with min_green_sec=8.0s and max_green_sec=45.0s enforcement (plus pedestrian demand offset).
- Physical weather dynamics in SUMO (edge speed, vehicle headway tau, deceleration, imperfection sigma).
- Verified trained SUMOIntersectionGNNEncoder checkpoint loading (never silent random weights).
- Accurate netOffset coordinate alignment so Three.js Digital Twin centers J0 at (0, 0).
"""

from __future__ import annotations

import math
import os
import sys
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    if tools not in sys.path:
        sys.path.append(tools)

try:
    import traci
    import traci.constants as tc
except ImportError:
    traci = None
    tc = None

try:
    import torch
    from models.gnn_encoder import load_trained_sumo_gnn
except ImportError:
    torch = None
    load_trained_sumo_gnn = None

from backend.emission_calculator import EmissionCalculator, get_weather_profile
from backend.emergency_service import EmergencyService
from backend.metrics_collector import MetricsCollector
from backend.traffic_state_collector import TrafficStateCollector

WEATHER_SPEED_FACTOR = {"clear": 1.0, "rain": 0.78, "fog": 0.62}
WEATHER_CODE = {"clear": 0.0, "rain": 0.5, "fog": 1.0}
INBOUND_EDGES = {"N": "N_in", "S": "S_in", "E": "E_in", "W": "W_in"}
ALL_EDGES = ["N_in", "S_in", "E_in", "W_in", "N_out", "S_out", "E_out", "W_out"]

# Signal phase state machine labels
PHASE_NS_GREEN = "NS_GREEN"
PHASE_NS_YELLOW = "NS_YELLOW"
PHASE_ALL_RED_TO_EW = "ALL_RED_TO_EW"
PHASE_EW_GREEN = "EW_GREEN"
PHASE_EW_YELLOW = "EW_YELLOW"
PHASE_ALL_RED_TO_NS = "ALL_RED_TO_NS"

BASE_DECEL_BY_TYPE = {"car": 3.5, "bus": 2.5, "emergency": 4.5}
BASE_SPEED_BY_TYPE = {"car": 13.89, "bus": 11.11, "emergency": 19.44}


def _read_net_offset(sumo_cfg_path: str) -> Tuple[float, float]:
    """Reads netOffset (x, y) from the referenced SUMO .net.xml so J0 maps to world (0, 0)."""
    try:
        cfg_dir = os.path.dirname(os.path.abspath(sumo_cfg_path))
        cfg_tree = ET.parse(sumo_cfg_path)
        net_el = cfg_tree.find(".//net-file")
        if net_el is None:
            return 120.0, 120.0
        net_path = os.path.join(cfg_dir, net_el.attrib["value"])
        if not os.path.exists(net_path):
            return 120.0, 120.0
        net_tree = ET.parse(net_path)
        loc_el = net_tree.find(".//location")
        if loc_el is not None and "netOffset" in loc_el.attrib:
            ox, oy = loc_el.attrib["netOffset"].split(",")
            return float(ox), float(oy)
    except Exception:
        pass
    return 120.0, 120.0


class SUMOTraCIController:
    def __init__(
        self,
        sumo_cfg: str = "sumo/intersection.sumocfg",
        tls_id: str = "J0",
        use_gui: bool = False,
        seed: int = 42,
        min_green_sec: float = 8.0,
        max_green_sec: float = 45.0,
        yellow_sec: float = 3.0,
        all_red_sec: float = 1.0,
        gnn_checkpoint: str = "models/checkpoints/sumo_gnn_encoder.pt",
        require_trained_gnn: bool = False,
        demand_scale: float = 1.0,
        pedestrian_demand: str = "low",
        emergency_priority_enabled: bool = True,
    ) -> None:
        self.sumo_cfg = sumo_cfg
        self.tls_id = tls_id
        self.use_gui = use_gui
        self.seed = seed
        self.base_min_green_sec = min_green_sec
        self.base_max_green_sec = max_green_sec
        self.yellow_sec = yellow_sec
        self.all_red_sec = all_red_sec
        self.demand_scale = max(0.3, min(2.5, float(demand_scale)))
        self.pedestrian_demand = pedestrian_demand
        self.emergency_priority_enabled = emergency_priority_enabled
        self.net_offset_x, self.net_offset_y = _read_net_offset(sumo_cfg)

        self.weather = "clear"
        self.controller = "full_ppo"
        self.started = False
        self.step_count = 0

        # Modular simulation services
        self.emission_calc = EmissionCalculator()
        self.emergency_svc = EmergencyService()
        self.metrics_collector = MetricsCollector(INBOUND_EDGES)
        self.state_collector = TrafficStateCollector()
        self.last_frame: Optional[Dict[str, Any]] = None
        self.last_sim_time: float = 0.0
        self._manual_veh_seq: int = 0
        self._configured_weather_vids: set[str] = set()
        self._subscribed_vids: set[str] = set()
        self._veh_sub_vars = (
            [
                tc.VAR_POSITION,
                tc.VAR_SPEED,
                tc.VAR_ACCELERATION,
                tc.VAR_ANGLE,
                tc.VAR_WAITING_TIME,
                tc.VAR_TYPE,
                tc.VAR_ROAD_ID,
                tc.VAR_LANE_INDEX,
                tc.VAR_ALLOWED_SPEED,
                tc.VAR_CO2EMISSION,
                tc.VAR_FUELCONSUMPTION,
                tc.VAR_NOXEMISSION,
                tc.VAR_COEMISSION,
                tc.VAR_HCEMISSION,
                tc.VAR_PMXEMISSION,
            ]
            if tc is not None
            else []
        )

        # Backward-compatible cumulative metric attributes
        self.cumulative_co2_kg = 0.0
        self.cumulative_fuel_l = 0.0
        self.cumulative_nox_g = 0.0
        self.cumulative_pmx_mg = 0.0
        self.throughput_total = 0

        # Signal safety state machine
        self.phase_state = PHASE_NS_GREEN
        self.phase_timer = 0.0
        self.tls_len = 8

        # Diagnostic counters (to prove RL actions execute safely and respect yellow clearance)
        self.requested_switches = 0
        self.executed_switches = 0
        self.blocked_early_switches = 0
        self.yellow_transitions = 0
        self.all_red_transitions = 0
        self.emergency_wait_accum = 0.0
        self.emergency_steps = 0

        # Validated trained GNN checkpoint (never silent random weights)
        self.gnn_model = None
        self.gnn_metadata: Dict[str, Any] = {"trained": False}
        self.gnn_checkpoint_verified = False
        if load_trained_sumo_gnn is not None:
            try:
                self.gnn_model, self.gnn_metadata = load_trained_sumo_gnn(
                    gnn_checkpoint, require_trained=require_trained_gnn
                )
                self.gnn_checkpoint_verified = bool(self.gnn_metadata.get("trained", False))
            except FileNotFoundError:
                if require_trained_gnn:
                    raise

    @property
    def min_green_sec(self) -> float:
        ped_extra = 4.0 if self.pedestrian_demand == "high" else 2.0 if self.pedestrian_demand == "medium" else 0.0
        return self.base_min_green_sec + ped_extra

    @property
    def max_green_sec(self) -> float:
        weather_extra = 6.0 if self.weather == "fog" else 4.0 if self.weather == "rain" else 0.0
        return self.base_max_green_sec + weather_extra

    def start(self, demand_scale: Optional[float] = None) -> None:
        if traci is None:
            raise RuntimeError(
                "TraCI not installed. Install Eclipse SUMO, set SUMO_HOME, and run `pip install traci sumolib`."
            )
        if not os.path.exists(self.sumo_cfg):
            raise FileNotFoundError(f"SUMO configuration file not found: {self.sumo_cfg}")

        if demand_scale is not None:
            self.demand_scale = max(0.3, min(2.5, float(demand_scale)))
        self.net_offset_x, self.net_offset_y = _read_net_offset(self.sumo_cfg)

        binary = "sumo-gui" if self.use_gui else "sumo"
        cmd = [
            binary,
            "-c",
            self.sumo_cfg,
            "--seed",
            str(self.seed),
            "--scale",
            f"{self.demand_scale:.3f}",
            "--no-step-log",
            "true",
            "--waiting-time-memory",
            "1000",
            "--start",
        ]
        try:
            traci.start(cmd)
        except Exception as exc:
            self.started = False
            raise RuntimeError(f"Failed to start SUMO via TraCI ({cmd}): {exc}") from exc
        self.started = True
        self.step_count = 0
        self.last_sim_time = 0.0
        self.last_frame = None
        self.phase_state = PHASE_NS_GREEN
        self.phase_timer = 0.0
        self.emission_calc.reset()
        self.emergency_svc.reset()
        self.metrics_collector.reset()
        self._configured_weather_vids.clear()
        self._subscribed_vids.clear()

        self.cumulative_co2_kg = 0.0
        self.cumulative_fuel_l = 0.0
        self.cumulative_nox_g = 0.0
        self.cumulative_pmx_mg = 0.0
        self.throughput_total = 0
        self.requested_switches = 0
        self.executed_switches = 0
        self.blocked_early_switches = 0
        self.yellow_transitions = 0
        self.all_red_transitions = 0
        self.emergency_wait_accum = 0.0
        self.emergency_steps = 0

        current_ryg = traci.trafficlight.getRedYellowGreenState(self.tls_id)
        self.tls_len = max(4, len(current_ryg))
        self._apply_ryg_for_phase()
        self.apply_weather(self.weather)

    def _build_ryg_string(self, ns_char: str, ew_char: str) -> str:
        """Maps NS and EW signal states dynamically to the compiled SUMO TLS link length."""
        half = self.tls_len // 2
        if self.started and traci is not None:
            links = traci.trafficlight.getControlledLinks(self.tls_id)
            chars = []
            for link_group in links:
                if not link_group:
                    chars.append("r")
                    continue
                in_lane = link_group[0][0]
                if in_lane.startswith("N_") or in_lane.startswith("S_"):
                    chars.append(ns_char)
                else:
                    chars.append(ew_char)
            if chars:
                return "".join(chars)
        return (ns_char * half) + (ew_char * (self.tls_len - half))

    def _apply_ryg_for_phase(self) -> None:
        if not self.started or traci is None:
            return
        if self.phase_state == PHASE_NS_GREEN:
            ryg = self._build_ryg_string("G", "r")
        elif self.phase_state == PHASE_NS_YELLOW:
            ryg = self._build_ryg_string("y", "r")
        elif self.phase_state == PHASE_EW_GREEN:
            ryg = self._build_ryg_string("r", "G")
        elif self.phase_state == PHASE_EW_YELLOW:
            ryg = self._build_ryg_string("r", "y")
        else:
            ryg = self._build_ryg_string("r", "r")
        traci.trafficlight.setRedYellowGreenState(self.tls_id, ryg)

    def can_switch_phase(self) -> bool:
        return (
            self.phase_state in (PHASE_NS_GREEN, PHASE_EW_GREEN)
            and self.phase_timer + 1e-6 >= self.min_green_sec
        )

    def request_phase_switch(self) -> bool:
        """Requests a phase change through mandatory YELLOW -> ALL_RED clearance."""
        self.requested_switches += 1
        if not self.can_switch_phase():
            self.blocked_early_switches += 1
            return False

        if self.phase_state == PHASE_NS_GREEN:
            self.phase_state = PHASE_NS_YELLOW
        else:
            self.phase_state = PHASE_EW_YELLOW
        self.phase_timer = 0.0
        self.executed_switches += 1
        self.yellow_transitions += 1
        self._apply_ryg_for_phase()
        return True

    def _advance_signal_fsm(self, dt: float) -> None:
        self.phase_timer += dt
        eps = 1e-6
        if self.phase_state == PHASE_NS_YELLOW and self.phase_timer + eps >= self.yellow_sec:
            self.phase_state = PHASE_ALL_RED_TO_EW
            self.phase_timer = 0.0
            self.all_red_transitions += 1
            self._apply_ryg_for_phase()
        elif self.phase_state == PHASE_ALL_RED_TO_EW and self.phase_timer + eps >= self.all_red_sec:
            self.phase_state = PHASE_EW_GREEN
            self.phase_timer = 0.0
            self._apply_ryg_for_phase()
        elif self.phase_state == PHASE_EW_YELLOW and self.phase_timer + eps >= self.yellow_sec:
            self.phase_state = PHASE_ALL_RED_TO_NS
            self.phase_timer = 0.0
            self.all_red_transitions += 1
            self._apply_ryg_for_phase()
        elif self.phase_state == PHASE_ALL_RED_TO_NS and self.phase_timer + eps >= self.all_red_sec:
            self.phase_state = PHASE_NS_GREEN
            self.phase_timer = 0.0
            self._apply_ryg_for_phase()
        elif self.phase_state in (PHASE_NS_GREEN, PHASE_EW_GREEN) and self.phase_timer + eps >= self.max_green_sec:
            self.request_phase_switch()

    def _apply_weather_to_vehicle(self, vid: str) -> None:
        profile = get_weather_profile(self.weather)
        vtype = traci.vehicle.getTypeID(vid)
        base_decel = BASE_DECEL_BY_TYPE.get(vtype, 3.5)
        base_spd = BASE_SPEED_BY_TYPE.get(vtype, 13.89)
        target_spd = base_spd * profile.speed_limit_factor
        traci.vehicle.setTau(vid, 1.0 * profile.headway_factor)
        traci.vehicle.setMinGap(vid, 2.5 * profile.headway_factor)
        traci.vehicle.setDecel(vid, base_decel * profile.decel_factor)
        traci.vehicle.setImperfection(vid, profile.sigma)
        curr_spd = float(traci.vehicle.getSpeed(vid))
        if curr_spd > target_spd + 0.2:
            traci.vehicle.slowDown(vid, target_spd, 1.5)
        traci.vehicle.setMaxSpeed(vid, target_spd)

    def apply_weather(self, weather: str) -> None:
        self.weather = weather if weather in WEATHER_SPEED_FACTOR else "clear"
        if not self.started or traci is None:
            return
        profile = get_weather_profile(self.weather)
        for edge_id in ALL_EDGES:
            traci.edge.setMaxSpeed(edge_id, 13.89 * profile.speed_limit_factor)
        self._configured_weather_vids.clear()
        for vid in traci.vehicle.getIDList():
            self._apply_weather_to_vehicle(vid)
            self._configured_weather_vids.add(vid)

    def dispatch_emergency(self, approach: str = "E") -> str:
        if not self.started or traci is None:
            raise RuntimeError("SUMO simulation not running.")
        sim_time = float(traci.simulation.getTime())
        return self.emergency_svc.dispatch(
            traci,
            approach=approach,
            sim_time=sim_time,
            priority_enabled=self.emergency_priority_enabled,
        )

    def add_normal_vehicle(self, approach: str = "N", vtype: str = "car") -> str:
        """Inserts a live vehicle into SUMO via TraCI on the selected approach route."""
        if not self.started or traci is None:
            raise RuntimeError("SUMO simulation not running.")
        route_map = {"N": "r_NS", "S": "r_SN", "E": "r_EW", "W": "r_WE"}
        app_key = approach if approach in route_map else "N"
        veh_type = vtype if vtype in ("car", "bus") else "car"
        sim_time = float(traci.simulation.getTime())
        self._manual_veh_seq += 1
        vid = f"MANUAL-{veh_type.upper()}-{int(round(sim_time * 10))}-{self._manual_veh_seq}"
        traci.vehicle.add(
            vehID=vid,
            routeID=route_map[app_key],
            typeID=veh_type,
            depart="now",
            departLane="best",
            departSpeed="max",
        )
        return vid

    def clear_vehicles(self) -> int:
        """Removes active vehicles currently in the SUMO simulation via TraCI."""
        if not self.started or traci is None:
            raise RuntimeError("SUMO simulation not running.")
        vids = list(traci.vehicle.getIDList())
        removed = 0
        for vid in vids:
            try:
                if vid in self._subscribed_vids:
                    traci.vehicle.unsubscribe(vid)
                traci.vehicle.remove(vid)
                removed += 1
            except Exception:
                pass
        self.emergency_svc.reset()
        self._configured_weather_vids.clear()
        self._subscribed_vids.clear()
        return removed

    def build_graph_node_features(self, approaches: Dict[str, Dict[str, Any]]) -> np.ndarray:
        """Builds the (5, 5) feature matrix for [J0, N_in, S_in, E_in, W_in]."""
        ns_green = 1.0 if self.phase_state == PHASE_NS_GREEN else 0.0
        ew_green = 1.0 if self.phase_state == PHASE_EW_GREEN else 0.0
        tot_v = sum(approaches[a]["count"] for a in ("N", "S", "E", "W"))
        tot_q = sum(approaches[a]["queue"] for a in ("N", "S", "E", "W"))
        avg_spd = float(np.mean([approaches[a]["avg_speed"] for a in ("N", "S", "E", "W")]))
        avg_w = float(np.mean([approaches[a]["avg_wait"] for a in ("N", "S", "E", "W")]))

        rows = [
            [min(1.0, tot_v / 32.0), min(1.0, tot_q / 24.0), min(1.0, avg_spd / 14.0), min(1.0, avg_w / 45.0), ns_green],
            [min(1.0, approaches["N"]["count"] / 10.0), min(1.0, approaches["N"]["queue"] / 10.0), min(1.0, approaches["N"]["avg_speed"] / 14.0), min(1.0, approaches["N"]["avg_wait"] / 45.0), ns_green],
            [min(1.0, approaches["S"]["count"] / 10.0), min(1.0, approaches["S"]["queue"] / 10.0), min(1.0, approaches["S"]["avg_speed"] / 14.0), min(1.0, approaches["S"]["avg_wait"] / 45.0), ns_green],
            [min(1.0, approaches["E"]["count"] / 10.0), min(1.0, approaches["E"]["queue"] / 10.0), min(1.0, approaches["E"]["avg_speed"] / 14.0), min(1.0, approaches["E"]["avg_wait"] / 45.0), ew_green],
            [min(1.0, approaches["W"]["count"] / 10.0), min(1.0, approaches["W"]["queue"] / 10.0), min(1.0, approaches["W"]["avg_speed"] / 14.0), min(1.0, approaches["W"]["avg_wait"] / 45.0), ew_green],
        ]
        return np.array(rows, dtype=np.float32)

    def infer_gnn_spatial_features(self, node_features: np.ndarray) -> Tuple[List[float], List[float]]:
        """Runs forward pass through the trained SUMOIntersectionGNNEncoder if loaded."""
        if self.gnn_model is None or not self.gnn_checkpoint_verified or torch is None:
            return [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]
        with torch.no_grad():
            x_t = torch.tensor(node_features, dtype=torch.float32)
            _, spatial_vec, next_q = self.gnn_model(x_t)
            return [round(float(v), 4) for v in spatial_vec.tolist()], [round(float(v), 4) for v in next_q.tolist()]

    def infer_gnn_embeddings(self, node_features: np.ndarray) -> Tuple[List[List[float]], List[float], List[float]]:
        """Returns (5x8 node embeddings, 4-dim spatial_vec, 4-dim next_queue_pred)."""
        if self.gnn_model is None or not self.gnn_checkpoint_verified or torch is None:
            return [[0.0] * 8 for _ in range(5)], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]
        with torch.no_grad():
            x_t = torch.tensor(node_features, dtype=torch.float32)
            emb, spatial_vec, next_q = self.gnn_model(x_t)
            return (
                [[round(float(val), 4) for val in row] for row in emb.tolist()],
                [round(float(v), 4) for v in spatial_vec.tolist()],
                [round(float(v), 4) for v in next_q.tolist()],
            )

    def step(self) -> Dict[str, Any]:
        if not self.started or traci is None:
            raise RuntimeError("SUMO simulation not started.")
        dt = float(traci.simulation.getDeltaT())
        self._advance_signal_fsm(dt)
        traci.simulationStep()
        self.step_count += 1
        sim_time = float(traci.simulation.getTime())

        # Subscribe newly departed vehicles once so all 15 attributes arrive in 1 TraCI batch
        departed_ids = list(traci.simulation.getDepartedIDList())
        for vid in departed_ids:
            if vid not in self._configured_weather_vids:
                self._apply_weather_to_vehicle(vid)
                self._configured_weather_vids.add(vid)
            if vid not in self._subscribed_vids and self._veh_sub_vars:
                traci.vehicle.subscribe(vid, self._veh_sub_vars)
                self._subscribed_vids.add(vid)

        sub_results = traci.vehicle.getAllSubscriptionResults() if self._veh_sub_vars else {}
        if not sub_results:
            veh_ids = list(traci.vehicle.getIDList())
            for vid in veh_ids:
                if vid not in self._configured_weather_vids:
                    self._apply_weather_to_vehicle(vid)
                    self._configured_weather_vids.add(vid)
                if vid not in self._subscribed_vids and self._veh_sub_vars:
                    traci.vehicle.subscribe(vid, self._veh_sub_vars)
                    self._subscribed_vids.add(vid)
            sub_results = traci.vehicle.getAllSubscriptionResults() if self._veh_sub_vars else {}

        raw_em_rows: List[Dict[str, Any]] = []
        raw_veh_rows: List[Dict[str, Any]] = []
        for vid, data in sub_results.items():
            if not data:
                continue
            sx, sy = data[tc.VAR_POSITION]
            speed = float(data[tc.VAR_SPEED])
            raw_em_rows.append(
                {
                    "id": vid,
                    "speed": speed,
                    "co2_mgps": float(data[tc.VAR_CO2EMISSION]),
                    "fuel_mgps": float(data[tc.VAR_FUELCONSUMPTION]),
                    "nox_mgps": float(data[tc.VAR_NOXEMISSION]),
                    "co_mgps": float(data[tc.VAR_COEMISSION]),
                    "hc_mgps": float(data[tc.VAR_HCEMISSION]),
                    "pmx_mgps": float(data[tc.VAR_PMXEMISSION]),
                }
            )
            raw_veh_rows.append(
                {
                    "id": vid,
                    "sx": sx,
                    "sy": sy,
                    "speed": speed,
                    "accel": float(data[tc.VAR_ACCELERATION]),
                    "angle_deg": float(data[tc.VAR_ANGLE]),
                    "wait": float(data[tc.VAR_WAITING_TIME]),
                    "vtype": str(data[tc.VAR_TYPE]),
                    "road_id": str(data[tc.VAR_ROAD_ID]),
                    "lane": int(data[tc.VAR_LANE_INDEX]),
                    "max_speed": float(data[tc.VAR_ALLOWED_SPEED]),
                }
            )

        emissions_snap, per_veh_em = self.emission_calc.step_from_vehicles(
            raw_em_rows, dt, self.weather
        )
        self.cumulative_co2_kg = emissions_snap["cumulativeCo2Kg"]
        self.cumulative_fuel_l = emissions_snap["cumulativeFuelL"]
        self.cumulative_nox_g = emissions_snap["cumulativeNoxG"]
        self.cumulative_pmx_mg = emissions_snap["cumulativePmxMg"]

        vehicles: List[Dict[str, Any]] = []
        for rv in raw_veh_rows:
            vid = rv["id"]
            wx = rv["sx"] - self.net_offset_x
            wz = -(rv["sy"] - self.net_offset_y)
            speed = rv["speed"]
            accel = rv["accel"]
            angle_deg = rv["angle_deg"]
            wait = rv["wait"]
            vtype = rv["vtype"]
            road_id = rv["road_id"]
            approach = road_id[:1] if road_id[:1] in ("N", "S", "E", "W") else "N"
            is_ev = "emergency" in vtype
            co2_gps, fuel_mlps = per_veh_em.get(vid, (0.0, 0.0))

            dist_stop = max(0.0, math.hypot(wx, wz) - 14.5) if road_id.endswith("_in") else -math.hypot(wx, wz)

            vehicles.append(
                {
                    "id": vid,
                    "type": "emergency" if is_ev else "bus" if "bus" in vtype else "car",
                    "approach": approach,
                    "roadId": road_id,
                    "lane": rv["lane"],
                    "x": round(wx, 2),
                    "z": round(wz, 2),
                    "heading": round(math.radians(180.0 - angle_deg), 4),
                    "speed": round(speed, 2),
                    "maxSpeed": round(rv["max_speed"], 2),
                    "acceleration": round(accel, 2),
                    "waitingTime": round(wait, 1),
                    "distanceToStopLine": round(dist_stop, 1),
                    "co2RateGps": round(co2_gps, 2),
                    "fuelRateMlps": round(fuel_mlps, 2),
                    "colorHex": "#DC2626" if is_ev else "#D97706" if "bus" in vtype else "#334155",
                }
            )

        ns_color = "green" if self.phase_state == PHASE_NS_GREEN else "yellow" if self.phase_state == PHASE_NS_YELLOW else "red"
        ew_color = "green" if self.phase_state == PHASE_EW_GREEN else "yellow" if self.phase_state == PHASE_EW_YELLOW else "red"

        approaches, summary = self.metrics_collector.update_step(
            traci, sim_time, self.weather, ns_color, ew_color, vehicles
        )
        self.throughput_total = self.metrics_collector.throughput_total

        active_ev = self.emergency_svc.update(
            sim_time, dt, vehicles, self.phase_state, self.emergency_priority_enabled
        )
        self.emergency_wait_accum = self.emergency_svc.total_delay_sec
        self.emergency_steps = self.emergency_svc.total_steps

        node_features = self.build_graph_node_features(approaches)
        node_embs, spatial_vec, gnn_next_q = self.infer_gnn_embeddings(node_features)

        switches_per_min = (self.executed_switches / max(1e-6, sim_time / 60.0)) if sim_time > 0 else 0.0

        frame_out = {
            "engineSource": "external_sumo_traci",
            "simTime": round(sim_time, 1),
            "stepCount": self.step_count,
            "weather": self.weather,
            "weatherCode": WEATHER_CODE.get(self.weather, 0.0),
            "weatherPhysics": get_weather_profile(self.weather).to_frontend_dict(),
            "vehicles": vehicles,
            "approaches": approaches,
            "summary": summary,
            "graphNodeFeatures": node_features.tolist(),
            "gnnNodeEmbeddings": node_embs,
            "gnnSpatialVector": spatial_vec,
            "gnnNextQueuePred": gnn_next_q,
            "gnnCheckpointVerified": self.gnn_checkpoint_verified,
            "emergency": {
                "active": active_ev is not None,
                "approach": active_ev["approach"] if active_ev else None,
                "waitSec": active_ev["delaySec"] if active_ev else 0.0,
            },
            "emergencyActive": active_ev,
            "emergencyHistory": self.emergency_svc.history,
            "signal": {
                "phase": self.phase_state,
                "phaseTimer": round(self.phase_timer, 2),
                "phaseElapsedSec": round(self.phase_timer, 2),
                "phaseTargetSec": round(self.max_green_sec, 1),
                "canSwitch": self.can_switch_phase(),
                "nsColor": ns_color,
                "ewColor": ew_color,
                "pedestrianCrossingActive": self.pedestrian_demand == "high"
                and self.phase_state in (PHASE_NS_GREEN, PHASE_EW_GREEN)
                and self.phase_timer < self.min_green_sec,
            },
            "signalDiagnostics": {
                "requestedSwitches": self.requested_switches,
                "executedSwitches": self.executed_switches,
                "blockedEarlySwitches": self.blocked_early_switches,
                "yellowTransitions": self.yellow_transitions,
                "allRedTransitions": self.all_red_transitions,
                "switchesPerMin": round(switches_per_min, 2),
            },
            "emissions": emissions_snap,
            "throughputTotal": self.throughput_total,
            "avgTravelTimeSec": summary["avgTravelTimeSec"],
        }
        self.last_sim_time = round(sim_time, 1)
        self.last_frame = frame_out
        return frame_out

    def get_observation(self, lstm_vec: Optional[List[float]] = None) -> Dict[str, Any]:
        """Returns structured AI observation via TrafficStateCollector."""
        if self.last_frame is None:
            raise RuntimeError("No simulation step executed yet.")
        return self.state_collector.collect(
            self.last_frame,
            lstm_vec=lstm_vec,
            min_green_sec=self.min_green_sec,
            max_green_sec=self.max_green_sec,
        )

    def status(self) -> Dict[str, Any]:
        """Returns current SUMO simulation status and safety diagnostics."""
        return {
            "started": self.started,
            "sumo_cfg": self.sumo_cfg,
            "tls_id": self.tls_id,
            "seed": self.seed,
            "step_count": self.step_count,
            "sim_time": self.last_sim_time,
            "phase_state": self.phase_state,
            "phase_timer": round(self.phase_timer, 2),
            "min_green_sec": self.min_green_sec,
            "max_green_sec": self.max_green_sec,
            "yellow_sec": self.yellow_sec,
            "all_red_sec": self.all_red_sec,
            "weather": self.weather,
            "demand_scale": self.demand_scale,
            "active_vehicles": len(self.last_frame["vehicles"]) if self.last_frame else 0,
            "throughput_total": self.throughput_total,
            "executed_switches": self.executed_switches,
            "yellow_transitions": self.yellow_transitions,
            "all_red_transitions": self.all_red_transitions,
        }

    def stop(self) -> None:
        self.close()

    def close(self) -> None:
        if self.started and traci is not None:
            try:
                traci.close()
            except Exception:
                pass
            finally:
                self.started = False
