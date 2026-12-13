"""Traffic performance & travel-time metrics collector for Eclipse SUMO + TraCI."""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, List

import numpy as np

from backend.emission_calculator import get_weather_profile


class MetricsCollector:
    """Computes genuine SUMO travel time, throughput, queues, speeds, and switch frequency."""

    def __init__(self, inbound_edges: Dict[str, str], edge_length_m: float = 109.6) -> None:
        self.inbound_edges = inbound_edges
        self.edge_length_m = edge_length_m
        self.depart_times: Dict[str, float] = {}
        self.completed_travel_times: List[float] = []
        self.arrival_timestamps: Deque[float] = deque()
        self.approach_arrivals: Dict[str, Deque[float]] = {a: deque() for a in ("N", "S", "E", "W")}
        self.throughput_total: int = 0

    def reset(self) -> None:
        self.depart_times.clear()
        self.completed_travel_times.clear()
        self.arrival_timestamps.clear()
        for q in self.approach_arrivals.values():
            q.clear()
        self.throughput_total = 0

    def update_step(
        self,
        traci_mod: Any,
        sim_time: float,
        weather: str,
        ns_color: str,
        ew_color: str,
        vehicles_raw: List[Dict[str, Any]],
    ) -> tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
        """Updates departure/arrival tracking and builds approach + summary metrics."""
        for vid in traci_mod.simulation.getDepartedIDList():
            self.depart_times[vid] = sim_time

        arrived_ids = list(traci_mod.simulation.getArrivedIDList())
        for vid in arrived_ids:
            t_dep = self.depart_times.pop(vid, None)
            if t_dep is not None and sim_time >= t_dep:
                self.completed_travel_times.append(sim_time - t_dep)
            self.arrival_timestamps.append(sim_time)
            self.throughput_total += 1

        # Trim 60-second rolling throughput window
        while self.arrival_timestamps and self.arrival_timestamps[0] < sim_time - 60.0:
            self.arrival_timestamps.popleft()
        window_sec = min(60.0, max(1.0, sim_time))
        throughput_vph = round((len(self.arrival_timestamps) / window_sec) * 3600.0)

        buckets: Dict[str, List[Dict[str, Any]]] = {"N": [], "S": [], "E": [], "W": []}
        inbound_set = set(self.inbound_edges.values())
        for v in vehicles_raw:
            if v.get("roadId") in inbound_set:
                buckets[v["approach"]].append(v)

        profile = get_weather_profile(weather)
        free_speed_mps = 13.89 * profile.speed_limit_factor

        approaches: Dict[str, Dict[str, Any]] = {}
        for a in ("N", "S", "E", "W"):
            b = buckets[a]
            count = len(b)
            queue = sum(1 for item in b if item["speed"] < 1.8)
            avg_spd_mps = float(np.mean([item["speed"] for item in b])) if b else free_speed_mps
            avg_wait = float(np.mean([item["waitingTime"] for item in b])) if b else 0.0
            # Occupancy on 2-lane inbound approach (~219m lane-meters, avg 7m spacing -> ~30 veh cap)
            occupancy_pct = min(100.0, round((count / 28.0) * 100.0, 1))
            sig_color = ns_color if a in ("N", "S") else ew_color
            inflow_vph = round((count / max(1.0, self.edge_length_m / max(2.0, avg_spd_mps))) * 3600.0)

            approaches[a] = {
                # Backend/training script compatibility keys
                "count": float(count),
                "queue": float(queue),
                "avg_speed": round(avg_spd_mps, 3),
                "avg_wait": round(avg_wait, 3),
                # Frontend SimulationTickFrame keys
                "approach": a,
                "vehicleCount": count,
                "queueLength": queue,
                "avgSpeedKmh": round(avg_spd_mps * 3.6, 1),
                "avgWaitingTimeSec": round(avg_wait, 2),
                "occupancyPct": occupancy_pct,
                "inflowVph": inflow_vph,
                "signalColor": sig_color,
            }

        all_speeds_kmh = [v["speed"] * 3.6 for v in vehicles_raw]
        all_waits = [v["waitingTime"] for v in vehicles_raw]
        total_queue = sum(approaches[a]["queueLength"] for a in ("N", "S", "E", "W"))
        avg_speed_kmh = float(np.mean(all_speeds_kmh)) if all_speeds_kmh else round(free_speed_mps * 3.6, 1)
        avg_wait_sec = float(np.mean(all_waits)) if all_waits else 0.0
        avg_travel_time = (
            float(np.mean(self.completed_travel_times))
            if self.completed_travel_times
            else (
                float(np.mean([sim_time - self.depart_times.get(v["id"], sim_time) for v in vehicles_raw]))
                if vehicles_raw
                else 0.0
            )
        )
        congestion_idx = min(
            100.0,
            round(
                (total_queue / 28.0) * 55.0 + max(0.0, 1.0 - avg_speed_kmh / 50.0) * 45.0,
                1,
            ),
        )

        summary = {
            "activeVehicles": len(vehicles_raw),
            "totalQueue": int(total_queue),
            "avgSpeedKmh": round(avg_speed_kmh, 1),
            "avgWaitingTimeSec": round(avg_wait_sec, 2),
            "throughputTotal": self.throughput_total,
            "throughputVph": throughput_vph,
            "congestionIndex": congestion_idx,
            "avgTravelTimeSec": round(avg_travel_time, 2),
        }
        return approaches, summary
