"""Structured traffic-state observation collector for AI controllers over SUMO + TraCI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


class TrafficStateCollector:
    """Produces typed, normalized observations from live SUMO + TraCI telemetry."""

    def collect(
        self,
        frame: Dict[str, Any],
        lstm_vec: Optional[List[float]] = None,
        min_green_sec: float = 8.0,
        max_green_sec: float = 45.0,
    ) -> Dict[str, Any]:
        app = frame["approaches"]
        sig = frame["signal"]
        summ = frame["summary"]
        em = frame["emissions"]

        ns_q = (app["N"]["queue"] + app["S"]["queue"]) / 16.0
        ew_q = (app["E"]["queue"] + app["W"]["queue"]) / 16.0
        ns_w = (app["N"]["avg_wait"] + app["S"]["avg_wait"]) / 60.0
        ew_w = (app["E"]["avg_wait"] + app["W"]["avg_wait"]) / 60.0
        avg_spd = float(np.mean([app[a]["avg_speed"] for a in ("N", "S", "E", "W")])) / 14.0
        phase_ns = 1.0 if sig["nsColor"] == "green" else 0.0
        phase_timer_norm = min(1.0, float(sig["phaseTimer"]) / max(1.0, max_green_sec))

        raw_lstm = list(lstm_vec[:4]) if lstm_vec else [ns_q, ew_q, ns_q, ew_q]
        while len(raw_lstm) < 4:
            raw_lstm.append(raw_lstm[-1] if raw_lstm else 0.0)
        lstm_vals = raw_lstm[:4]
        spatial_vals = list(frame.get("gnnSpatialVector", [0.0, 0.0, 0.0, 0.0])[:4])
        ev_info = frame["emergency"]
        ev_ns = 1.0 if (ev_info["active"] and ev_info["approach"] in ("N", "S")) else 0.0
        ev_ew = 1.0 if (ev_info["active"] and ev_info["approach"] in ("E", "W")) else 0.0

        obs_18d = [
            round(float(v), 5)
            for v in (
                [ns_q, ew_q, ns_w, ew_w, avg_spd, phase_ns, phase_timer_norm]
                + lstm_vals
                + spatial_vals
                + [float(frame["weatherCode"]), ev_ns, ev_ew]
            )
        ]

        return {
            "engineSource": frame["engineSource"],
            "simTime": frame["simTime"],
            "weather": frame["weather"],
            "weatherCode": frame["weatherCode"],
            "signal": {
                "phase": sig["phase"],
                "phaseTimer": sig["phaseTimer"],
                "minGreenSec": min_green_sec,
                "maxGreenSec": max_green_sec,
                "canSwitch": sig["canSwitch"],
                "nsColor": sig["nsColor"],
                "ewColor": sig["ewColor"],
            },
            "approaches": {
                a: {
                    "vehicleCount": app[a]["vehicleCount"],
                    "queueLength": app[a]["queueLength"],
                    "avgSpeedMps": app[a]["avg_speed"],
                    "avgSpeedKmh": app[a]["avgSpeedKmh"],
                    "avgWaitingTimeSec": app[a]["avgWaitingTimeSec"],
                    "occupancyPct": app[a]["occupancyPct"],
                    "inflowVph": app[a]["inflowVph"],
                }
                for a in ("N", "S", "E", "W")
            },
            "metricsSummary": dict(summ),
            "emissions": dict(em),
            "emergency": dict(ev_info),
            "graphNodeFeatures": frame["graphNodeFeatures"],
            "gnnSpatialVector": spatial_vals,
            "observationVector18d": obs_18d,
        }
