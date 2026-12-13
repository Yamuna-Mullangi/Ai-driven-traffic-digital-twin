"""Stage 2 verification tests for SUMO + TraCI controller, weather physics, EV tracking, and safety FSM."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.sumo_controller import (
    PHASE_ALL_RED_TO_EW,
    PHASE_EW_GREEN,
    PHASE_NS_GREEN,
    PHASE_NS_YELLOW,
    SUMOTraCIController,
)


def test_sumo_controller_safety_weather_emergency_and_metrics() -> None:
    ctrl = SUMOTraCIController(seed=42, require_trained_gnn=False)
    ctrl.start(demand_scale=1.0)
    try:
        assert ctrl.net_offset_x == 120.0
        assert ctrl.net_offset_y == 120.0
        assert ctrl.phase_state == PHASE_NS_GREEN

        # Early switch before min_green (8s) must be blocked
        for _ in range(20):  # 2.0s
            ctrl.step()
        assert ctrl.can_switch_phase() is False
        assert ctrl.request_phase_switch() is False
        assert ctrl.blocked_early_switches == 1

        # Advance past min_green (8.0s) and switch -> must go through YELLOW then ALL_RED then EW_GREEN
        for _ in range(65):  # +6.5s = 8.5s
            ctrl.step()
        assert ctrl.can_switch_phase() is True
        assert ctrl.request_phase_switch() is True
        assert ctrl.phase_state == PHASE_NS_YELLOW
        assert ctrl.yellow_transitions == 1

        for _ in range(30):  # 3.0s yellow
            frame = ctrl.step()
        assert ctrl.phase_state == PHASE_ALL_RED_TO_EW
        assert ctrl.all_red_transitions == 1

        for _ in range(10):  # 1.0s all-red
            frame = ctrl.step()
        assert ctrl.phase_state == PHASE_EW_GREEN

        # Verify coordinates are centered around J0=(0,0) in [-120, 120]
        assert len(frame["vehicles"]) > 0
        for v in frame["vehicles"]:
            assert -125.0 <= v["x"] <= 125.0
            assert -125.0 <= v["z"] <= 125.0

        # Verify emissions & metrics keys
        assert frame["emissions"]["co2RateGps"] > 0.0
        assert frame["emissions"]["fuelRateMlps"] > 0.0
        assert frame["emissions"]["noxRateMgps"] >= 0.0
        assert "queueLength" in frame["approaches"]["N"]
        assert "avgSpeedKmh" in frame["approaches"]["N"]
        assert "avgTravelTimeSec" in frame["summary"]

        # Verify weather changes vehicle physics
        ctrl.apply_weather("fog")
        for _ in range(10):
            frame = ctrl.step()
        assert frame["weather"] == "fog"
        assert frame["weatherPhysics"]["speedLimitFactor"] == 0.62
        assert all(v["maxSpeed"] <= 19.44 * 0.62 + 0.05 for v in frame["vehicles"])

        # Verify emergency vehicle dispatch & tracking
        ev_id = ctrl.dispatch_emergency("E")
        for _ in range(30):
            frame = ctrl.step()
        assert frame["emergency"]["active"] is True
        assert frame["emergencyActive"]["vehicleId"] == ev_id
        assert frame["emergencyActive"]["approach"] == "E"
    finally:
        ctrl.close()
