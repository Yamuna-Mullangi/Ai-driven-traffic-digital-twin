"""Emergency vehicle lifecycle tracking & safe preemption service for SUMO + TraCI."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

ROUTE_MAP = {"N": "r_NS", "S": "r_SN", "E": "r_EW", "W": "r_WE"}


class EmergencyService:
    """Tracks emergency vehicles inside SUMO and coordinates safe green-wave preemption."""

    def __init__(self, stop_line_dist_m: float = 14.5) -> None:
        self.stop_line_dist_m = stop_line_dist_m
        self.active_event: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self.completed_travel_times: List[float] = []
        self.total_delay_sec: float = 0.0
        self.total_steps: int = 0
        self._ev_counter: int = 0

    def reset(self) -> None:
        self.active_event = None
        self.history = []
        self.completed_travel_times = []
        self.total_delay_sec = 0.0
        self.total_steps = 0
        self._ev_counter = 0

    def dispatch(
        self,
        traci_mod: Any,
        approach: str = "E",
        sim_time: float = 0.0,
        priority_enabled: bool = True,
    ) -> str:
        approach = approach if approach in ROUTE_MAP else "E"
        self._ev_counter += 1
        vid = f"EV-{int(round(sim_time * 10))}-{self._ev_counter}"
        traci_mod.vehicle.add(vid, ROUTE_MAP[approach], typeID="emergency", departLane="best")

        self.active_event = {
            "vehicleId": vid,
            "approach": approach,
            "lane": 1,
            "distanceMeters": 105.0,
            "etaSec": 6.0,
            "status": "approaching",
            "signalAction": (
                "Monitoring corridor for safe preemption"
                if priority_enabled
                else "Priority disabled (normal signal operation)"
            ),
            "spawnSimTime": round(sim_time, 1),
            "clearSimTime": None,
            "hasEnteredNetwork": False,
            "delaySec": 0.0,
            "estimatedTimeSavedSec": 0.0,
        }
        return vid

    def update(
        self,
        sim_time: float,
        dt: float,
        vehicles_raw: List[Dict[str, Any]],
        phase_state: str,
        priority_enabled: bool,
    ) -> Optional[Dict[str, Any]]:
        """Updates active EV state from live SUMO vehicle telemetry."""
        ev_rows = [v for v in vehicles_raw if v["type"] == "emergency"]

        if not ev_rows:
            if (
                self.active_event is not None
                and self.active_event["clearSimTime"] is None
                and bool(self.active_event.get("hasEnteredNetwork", False))
            ):
                travel_t = max(0.0, round(sim_time - float(self.active_event["spawnSimTime"]), 2))
                self.completed_travel_times.append(travel_t)
                self.active_event["status"] = "cleared"
                self.active_event["clearSimTime"] = round(sim_time, 1)
                self.active_event["travelTimeSec"] = travel_t
                self.active_event["distanceMeters"] = 0.0
                self.active_event["etaSec"] = 0.0
                self.active_event["signalAction"] = "Corridor cleared; normal adaptive control resumed"
                self.history.insert(0, dict(self.active_event))
                self.history = self.history[:20]
                self.active_event = None
                return None
            # EV may still be queued for SUMO departure insertion on its dispatch step
            return dict(self.active_event) if self.active_event is not None else None

        ev = ev_rows[0]
        x, z = float(ev["x"]), float(ev["z"])
        dist_center = math.hypot(x, z)
        approach = str(ev["approach"])
        speed = float(ev["speed"])
        road_id = str(ev.get("roadId", ""))

        # Determine whether EV is still on inbound leg approaching J0
        is_inbound = road_id.endswith("_in") or road_id.startswith(":J0")
        dist_to_stop = max(0.0, dist_center - self.stop_line_dist_m) if is_inbound else 0.0

        if speed < 1.5 and is_inbound:
            self.total_delay_sec += dt
            if self.active_event is not None:
                self.active_event["delaySec"] = round(float(self.active_event["delaySec"]) + dt, 2)
        self.total_steps += 1

        if self.active_event is None or self.active_event["vehicleId"] != ev["id"]:
            self.active_event = {
                "vehicleId": ev["id"],
                "approach": approach,
                "lane": int(ev["lane"]),
                "distanceMeters": round(dist_to_stop, 1),
                "etaSec": round(dist_to_stop / max(2.0, speed), 1),
                "status": "approaching",
                "signalAction": "Detected emergency vehicle in SUMO corridor",
                "spawnSimTime": round(sim_time, 1),
                "clearSimTime": None,
                "hasEnteredNetwork": True,
                "delaySec": round(float(ev["waitingTime"]), 2),
                "estimatedTimeSavedSec": 0.0,
            }
        else:
            self.active_event["hasEnteredNetwork"] = True

        ev_axis = "NS" if approach in ("N", "S") else "EW"
        is_green = (ev_axis == "NS" and phase_state == "NS_GREEN") or (
            ev_axis == "EW" and phase_state == "EW_GREEN"
        )

        if not is_inbound and dist_center > 12.0:
            status = "clearing"
            action_msg = f"EV past J0 ({ev_axis}); releasing green wave"
        elif priority_enabled and dist_to_stop < 95.0:
            status = "preempting"
            action_msg = (
                f"Holding {ev_axis} Green Corridor until EV clearance"
                if is_green
                else f"Safe yellow transition -> Preempting {ev_axis} Green"
            )
        else:
            status = "approaching"
            action_msg = (
                "Monitoring corridor for safe preemption"
                if priority_enabled
                else "Priority disabled (normal signal operation)"
            )

        self.active_event["approach"] = approach
        self.active_event["lane"] = int(ev["lane"])
        self.active_event["distanceMeters"] = round(dist_to_stop, 1)
        self.active_event["etaSec"] = round(dist_to_stop / max(2.0, speed), 1)
        self.active_event["status"] = status
        self.active_event["signalAction"] = action_msg
        if priority_enabled:
            self.active_event["estimatedTimeSavedSec"] = round(
                max(0.0, 14.0 - float(self.active_event["delaySec"])), 1
            )
        return dict(self.active_event)

    def needs_preemption_switch(
        self,
        phase_state: str,
        can_switch: bool,
        priority_enabled: bool,
    ) -> bool:
        """Returns True when an active inbound EV faces red/yellow and a safe switch is allowed."""
        if not priority_enabled or not can_switch or self.active_event is None:
            return False
        if self.active_event["status"] == "clearing":
            return False
        app = self.active_event["approach"]
        if app in ("N", "S") and phase_state != "NS_GREEN":
            return True
        if app in ("E", "W") and phase_state != "EW_GREEN":
            return True
        return False

    def should_hold_green_for_ev(
        self,
        phase_state: str,
        priority_enabled: bool,
    ) -> bool:
        """Returns True when an active inbound EV already has green and must not be cut off."""
        if not priority_enabled or self.active_event is None:
            return False
        if self.active_event["status"] in ("clearing", "cleared"):
            return False
        app = self.active_event["approach"]
        if app in ("N", "S") and phase_state == "NS_GREEN":
            return True
        if app in ("E", "W") and phase_state == "EW_GREEN":
            return True
        return False
