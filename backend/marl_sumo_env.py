"""Native SUMO Multi-Agent (2x2 Grid: J0, J1, J2, J3) Environment for GNN + MARL.

Controls all 4 interacting signalized intersections simultaneously over TraCI:
- Independent safety FSM per intersection (min_green=8s, yellow=3s, all_red=1s, max_green=45s)
- Real physical vehicle platoons traveling between J0<->J1, J0<->J2, J1<->J3, J2<->J3
- Inter-intersection neighbor graph feature matrix X (4 junctions x 8 features)
- Cooperative neighbor-coupled MARL reward:
    r_i(t) = r_local(i) + coop_weight * mean_{j in N(i)} r_local(j)
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    if os.path.isdir(tools) and tools not in sys.path:
        sys.path.insert(0, tools)

try:
    import traci
except ImportError:
    traci = None

from models.gnn_encoder import GRID_2X2_JUNCTIONS, GRID_2X2_NEIGHBORS

JUNCTION_INBOUND_EDGES: Dict[str, Dict[str, str]] = {
    "J0": {"N": "N0_J0", "S": "J2_J0", "E": "J1_J0", "W": "W0_J0"},
    "J1": {"N": "N1_J1", "S": "J3_J1", "E": "E0_J1", "W": "J0_J1"},
    "J2": {"N": "J0_J2", "S": "S0_J2", "E": "J3_J2", "W": "W1_J2"},
    "J3": {"N": "J1_J3", "S": "S1_J3", "E": "E1_J3", "W": "J2_J3"},
}

WEATHER_SPEED_FACTOR = {"clear": 1.0, "rain": 0.78, "fog": 0.62}


class _JunctionFSM:
    def __init__(self, tls_id: str, min_green: float = 8.0, max_green: float = 45.0, yellow: float = 3.0, all_red: float = 1.0):
        self.tls_id = tls_id
        self.min_green = min_green
        self.max_green = max_green
        self.yellow = yellow
        self.all_red = all_red
        self.phase = "NS_GREEN"
        self.timer = 0.0
        self.switches = 0
        self.yellows = 0

    def can_switch(self) -> bool:
        return self.phase in ("NS_GREEN", "EW_GREEN") and self.timer >= self.min_green

    def _apply_ryg(self) -> None:
        links = traci.trafficlight.getControlledLinks(self.tls_id)
        ns_edges = {JUNCTION_INBOUND_EDGES[self.tls_id]["N"], JUNCTION_INBOUND_EDGES[self.tls_id]["S"]}
        ns_c = "G" if self.phase == "NS_GREEN" else "y" if self.phase == "NS_YELLOW" else "r"
        ew_c = "G" if self.phase == "EW_GREEN" else "y" if self.phase == "EW_YELLOW" else "r"
        chars = []
        for lg in links:
            if not lg:
                chars.append("r")
                continue
            in_edge = lg[0][0].rsplit("_", 1)[0]
            chars.append(ns_c if in_edge in ns_edges else ew_c)
        traci.trafficlight.setRedYellowGreenState(self.tls_id, "".join(chars))

    def request_switch(self) -> bool:
        if not self.can_switch():
            return False
        self.phase = "NS_YELLOW" if self.phase == "NS_GREEN" else "EW_YELLOW"
        self.timer = 0.0
        self.switches += 1
        self.yellows += 1
        self._apply_ryg()
        return True

    def tick(self, dt: float) -> None:
        self.timer += dt
        if self.phase == "NS_YELLOW" and self.timer >= self.yellow:
            self.phase = "ALL_RED_EW"
            self.timer = 0.0
            self._apply_ryg()
        elif self.phase == "ALL_RED_EW" and self.timer >= self.all_red:
            self.phase = "EW_GREEN"
            self.timer = 0.0
            self._apply_ryg()
        elif self.phase == "EW_YELLOW" and self.timer >= self.yellow:
            self.phase = "ALL_RED_NS"
            self.timer = 0.0
            self._apply_ryg()
        elif self.phase == "ALL_RED_NS" and self.timer >= self.all_red:
            self.phase = "NS_GREEN"
            self.timer = 0.0
            self._apply_ryg()
        elif self.phase in ("NS_GREEN", "EW_GREEN") and self.timer >= self.max_green:
            self.request_switch()


class MultiIntersectionSUMOEnv:
    """Multi-Agent Reinforcement Learning environment over SUMO 2x2 Grid (J0, J1, J2, J3)."""

    def __init__(
        self,
        sumo_cfg: str = "sumo/grid_2x2.sumocfg",
        use_gui: bool = False,
        seed: int = 42,
        weather: str = "clear",
        coop_weight: float = 0.35,
    ):
        self.sumo_cfg = sumo_cfg
        self.use_gui = use_gui
        self.seed = seed
        self.weather = weather
        self.coop_weight = coop_weight
        self.fsms: Dict[str, _JunctionFSM] = {}
        self.prev_waits: Dict[str, float] = {j: 0.0 for j in GRID_2X2_JUNCTIONS}
        self.started = False

    def reset(self, seed: int | None = None, weather: str | None = None) -> np.ndarray:
        if self.started:
            self.close()
        if traci is None:
            raise RuntimeError("TraCI is required for MultiIntersectionSUMOEnv. Install Eclipse SUMO.")
        if seed is not None:
            self.seed = seed
        if weather is not None:
            self.weather = weather

        binary = "sumo-gui" if self.use_gui else "sumo"
        traci.start([binary, "-c", self.sumo_cfg, "--seed", str(self.seed), "--no-step-log", "true", "--start"])
        self.started = True

        # Apply weather speed limit across all inbound edges
        speed_lim = 13.89 * WEATHER_SPEED_FACTOR.get(self.weather, 1.0)
        for edge_map in JUNCTION_INBOUND_EDGES.values():
            for edge_id in edge_map.values():
                traci.edge.setMaxSpeed(edge_id, speed_lim)

        self.fsms = {j: _JunctionFSM(j) for j in GRID_2X2_JUNCTIONS}
        for fsm in self.fsms.values():
            fsm._apply_ryg()
        self.prev_waits = {j: 0.0 for j in GRID_2X2_JUNCTIONS}
        return self.get_graph_observations()

    def get_graph_observations(self) -> np.ndarray:
        """Returns (4, 8) matrix of per-junction local states for GNN message passing."""
        obs = np.zeros((4, 8), dtype=np.float32)
        for idx, j_id in enumerate(GRID_2X2_JUNCTIONS):
            edges = JUNCTION_INBOUND_EDGES[j_id]
            ns_q = traci.edge.getLastStepHaltingNumber(edges["N"]) + traci.edge.getLastStepHaltingNumber(edges["S"])
            ew_q = traci.edge.getLastStepHaltingNumber(edges["E"]) + traci.edge.getLastStepHaltingNumber(edges["W"])
            ns_w = traci.edge.getWaitingTime(edges["N"]) + traci.edge.getWaitingTime(edges["S"])
            ew_w = traci.edge.getWaitingTime(edges["E"]) + traci.edge.getWaitingTime(edges["W"])
            avg_spd = float(np.mean([traci.edge.getLastStepMeanSpeed(e) for e in edges.values()]))
            ev_present = any(
                "emergency" in traci.vehicle.getTypeID(vid)
                for e in edges.values()
                for vid in traci.edge.getLastStepVehicleIDs(e)
            )
            fsm = self.fsms[j_id]
            obs[idx] = [
                min(1.0, ns_q / 20.0),
                min(1.0, ew_q / 20.0),
                min(1.0, ns_w / 120.0),
                min(1.0, ew_w / 120.0),
                min(1.0, avg_spd / 14.0),
                1.0 if fsm.phase == "NS_GREEN" else 0.0,
                min(1.0, fsm.timer / 45.0),
                1.0 if ev_present else 0.0,
            ]
        return obs

    def step_decision(self, actions: Dict[str, int], decision_sec: float = 5.0) -> Tuple[np.ndarray, Dict[str, float], Dict]:
        """Applies multi-agent actions across J0..J3, simulates `decision_sec`, returns cooperative rewards."""
        switched: Dict[str, bool] = {}
        for j_id in GRID_2X2_JUNCTIONS:
            switched[j_id] = self.fsms[j_id].request_switch() if actions.get(j_id, 0) == 1 else False

        dt = traci.simulation.getDeltaT()
        n_ticks = max(1, int(round(decision_sec / dt)))
        for _ in range(n_ticks):
            for fsm in self.fsms.values():
                fsm.tick(dt)
            traci.simulationStep()

        next_obs = self.get_graph_observations()
        local_rewards: Dict[str, float] = {}
        total_wait_sum = 0.0
        total_queue_sum = 0.0

        for idx, j_id in enumerate(GRID_2X2_JUNCTIONS):
            edges = JUNCTION_INBOUND_EDGES[j_id]
            curr_wait = sum(traci.edge.getWaitingTime(e) for e in edges.values())
            curr_queue = sum(traci.edge.getLastStepHaltingNumber(e) for e in edges.values())
            delta_wait = curr_wait - self.prev_waits[j_id]
            self.prev_waits[j_id] = curr_wait

            local_rewards[j_id] = float(
                -0.04 * delta_wait - 0.16 * curr_queue - (0.35 if switched[j_id] else 0.0)
            )
            total_wait_sum += curr_wait
            total_queue_sum += curr_queue

        # Cooperative MARL reward: blend local junction reward with adjacent neighbor rewards
        coop_rewards: Dict[str, float] = {}
        for j_id in GRID_2X2_JUNCTIONS:
            nbrs = GRID_2X2_NEIGHBORS[j_id]
            nbr_mean = float(np.mean([local_rewards[n] for n in nbrs]))
            coop_rewards[j_id] = round(local_rewards[j_id] + self.coop_weight * nbr_mean, 4)

        info = {
            "sim_time": round(traci.simulation.getTime(), 1),
            "total_queue": total_queue_sum,
            "total_wait": round(total_wait_sum, 2),
            "can_switch": {j: self.fsms[j].can_switch() for j in GRID_2X2_JUNCTIONS},
            "phases": {j: self.fsms[j].phase for j in GRID_2X2_JUNCTIONS},
            "local_rewards": local_rewards,
        }
        return next_obs, coop_rewards, info

    def close(self) -> None:
        if self.started and traci is not None:
            traci.close()
            self.started = False
