"""Phase 6 Verification Tests: Emergency Lifecycle, Weather Physics, NOx & Demand Scaling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.sumo_controller import SUMOTraCIController

RESULTS_DIR = ROOT / "results"


def test_nox_fuel_co2_emissions_and_demand_scaling() -> None:
    tp_by_scale = {}
    nox_by_scale = {}
    for scale in (0.5, 2.0):
        ctrl = SUMOTraCIController(seed=42, demand_scale=scale, require_trained_gnn=False)
        ctrl.start(demand_scale=scale)
        try:
            frame = {}
            for _ in range(300):  # 30s
                frame = ctrl.step()
            em = frame["emissions"]
            assert em["cumulativeCo2Kg"] > 0.0
            assert em["cumulativeFuelL"] > 0.0
            assert em["cumulativeNoxG"] > 0.0
            tp_by_scale[scale] = ctrl.throughput_total
            nox_by_scale[scale] = em["cumulativeNoxG"]
        finally:
            ctrl.close()

    assert tp_by_scale[2.0] > tp_by_scale[0.5]
    assert nox_by_scale[2.0] > nox_by_scale[0.5]


def test_phase6_scenario_outputs_and_simulation_labeling() -> None:
    res_path = RESULTS_DIR / "phase6_scenario_results.json"
    assert res_path.is_file(), "Missing results/phase6_scenario_results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    assert data["data_origin"] == "simulation_generated_sumo_traci"
    assert "simulation-generated" in data["disclaimer"].lower()

    for s_key in ("0.5", "1.0", "1.5", "2.0"):
        assert s_key in data["demand_variation_0.5_to_2.0"]
    for sc in ("normal", "congested", "emergency", "rain", "fog", "combined_rain_ev", "combined_fog_ev"):
        block = data["scenario_matrix"][sc]["lstm_gnn_ppo"]
        for k in (
            "ev_travel_time_sec",
            "ev_wait_time_sec",
            "general_wait_time_sec",
            "avg_queue_veh",
            "throughput_veh",
            "co2_kg",
            "nox_g",
            "fuel_l",
        ):
            assert k in block
    assert data["scenario_matrix"]["emergency"]["lstm_gnn_ppo"]["ev_travel_time_sec"]["mean"] > 0.0
