"""Phase 9 verification tests for Weather Physics, Emergency Corridor Priority & Comparisons."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import traci

from backend.sumo_controller import SUMOTraCIController


def test_weather_modifies_sumo_vehicle_physics_and_emissions() -> None:
    speeds_by_w = {}
    mingaps_by_w = {}
    taus_by_w = {}

    for weather in ("clear", "rain", "fog"):
        ctrl = SUMOTraCIController(seed=42, demand_scale=1.0, require_trained_gnn=False)
        ctrl.start(demand_scale=1.0)
        try:
            ctrl.apply_weather(weather)
            frame = {}
            for _ in range(80):  # 8.0s
                frame = ctrl.step()
            assert frame["weather"] == weather
            vids = [v["id"] for v in frame["vehicles"]]
            assert len(vids) > 0
            speeds_by_w[weather] = frame["vehicles"][0]["maxSpeed"]
            mingaps_by_w[weather] = traci.vehicle.getMinGap(vids[0])
            taus_by_w[weather] = traci.vehicle.getTau(vids[0])
        finally:
            ctrl.close()

    assert speeds_by_w["fog"] < speeds_by_w["rain"] < speeds_by_w["clear"]
    assert mingaps_by_w["fog"] > mingaps_by_w["rain"] > mingaps_by_w["clear"]
    assert taus_by_w["fog"] > taus_by_w["rain"] > taus_by_w["clear"]


def test_emergency_corridor_detection_safe_preemption_hold_and_resume() -> None:
    ctrl = SUMOTraCIController(seed=42, demand_scale=1.0, require_trained_gnn=False, emergency_priority_enabled=True)
    ctrl.start(demand_scale=1.0)
    try:
        # Step 9.0s in NS_GREEN so min_green is satisfied, then dispatch East ambulance
        for _ in range(90):
            ctrl.step()
        ev_id = ctrl.dispatch_emergency("E")
        saw_preempt = False
        saw_hold = False
        saw_cleared = False

        for _ in range(250):  # 25.0s
            frame = ctrl.step()
            allow_sw = bool(frame["signal"]["canSwitch"])
            if ctrl.emergency_svc.needs_preemption_switch(frame["signal"]["phase"], allow_sw, True):
                ctrl.request_phase_switch()
            if ctrl.emergency_svc.should_hold_green_for_ev(frame["signal"]["phase"], True):
                saw_hold = True
            ev_act = frame.get("emergencyActive")
            if ev_act and ev_act["status"] == "preempting":
                saw_preempt = True
            if ev_act is None and len(ctrl.emergency_svc.history) > 0:
                saw_cleared = True
                break

        assert saw_preempt is True
        assert saw_hold is True
        assert saw_cleared is True
        assert ctrl.emergency_svc.history[0]["vehicleId"] == ev_id
        assert ctrl.emergency_svc.history[0]["status"] == "cleared"
        assert ctrl.emergency_svc.completed_travel_times[0] > 0.0
        assert ctrl.yellow_transitions >= 1
        assert ctrl.all_red_transitions >= 1
        assert ctrl.blocked_early_switches == 0
    finally:
        ctrl.close()


def test_phase9_saved_results_and_plots() -> None:
    p9 = json.loads((ROOT / "results" / "phase9_weather_emergency_results.json").read_text(encoding="utf-8"))
    assert p9["emergency_lifecycle"]["resumed_normal_adaptive_after_clear"] is True
    assert p9["emergency_lifecycle"]["blocked_unsafe_switches"] == 0
    for sc in ("clear_ev_E", "rain_ev_N", "fog_ev_E"):
        for mode in ("normal_control", "weather_aware", "emergency_aware", "combined_weather_ev"):
            row = p9["mode_comparison"][sc]["modes"][mode]
            assert "ev_travel_time_sec" in row
            assert "ev_wait_time_sec" in row
            assert "co2_kg" in row
            assert "fuel_l" in row
            assert row["blocked_early_switches_total"] == 0

    for fig in p9["plot_files"].values():
        assert (ROOT / fig["png"]).is_file()
        assert (ROOT / fig["svg"]).is_file()
