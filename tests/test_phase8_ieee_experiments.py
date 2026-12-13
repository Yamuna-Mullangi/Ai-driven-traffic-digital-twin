"""Phase 8 IEEE Research Experiments Verification Tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.sumo_controller import SUMOTraCIController

RESULTS_DIR = ROOT / "results"


def test_pmx_nox_co2_fuel_sumo_tracking() -> None:
    ctrl = SUMOTraCIController(seed=42, demand_scale=1.5, require_trained_gnn=False)
    ctrl.start(demand_scale=1.5)
    try:
        frame = {}
        for _ in range(250):  # 25s
            frame = ctrl.step()
        em = frame["emissions"]
        assert em["cumulativeCo2Kg"] > 0.0
        assert em["cumulativeNoxG"] > 0.0
        assert em["cumulativePmxMg"] > 0.0
        assert em["cumulativeFuelL"] > 0.0
    finally:
        ctrl.close()


def test_phase8_ieee_results_configs_and_figures() -> None:
    res_p = RESULTS_DIR / "phase8_ieee_results.json"
    cfg_p = RESULTS_DIR / "phase8_ieee_experiment_config.json"
    assert res_p.is_file(), "Missing results/phase8_ieee_results.json"
    assert cfg_p.is_file(), "Missing results/phase8_ieee_experiment_config.json"

    data = json.loads(res_p.read_text(encoding="utf-8"))
    # Task 1: 5 prediction models across 4 horizons
    assert [h["horizon_min"] for h in data["prediction_comparison"]["horizons"]] == [5, 15, 30, 60]
    for h in data["prediction_comparison"]["horizons"]:
        for m in ("persistence", "historical_average", "lstm", "gcn", "lstm_gcn"):
            assert {"mae", "rmse", "mape"}.issubset(h[m].keys())

    # Task 2 & 3 & 5 & 6: 8 controllers x 5 seeds with emissions & CI stats
    strats = [r["strategy"] for r in data["controller_benchmark_8"]]
    assert strats == ["fixed_time", "actuated", "max_pressure", "dqn", "ppo", "lstm_ppo", "gnn_ppo", "lstm_gnn_ppo"]
    for row in data["controller_benchmark_8"]:
        assert len(row["per_seed"]) == 5
        for m in ("avg_wait_sec", "avg_queue_veh", "avg_travel_time_sec", "avg_delay_sec", "throughput_veh", "co2_kg", "nox_g", "pmx_mg", "fuel_l"):
            assert "ci95" in row["aggregate"][m]

    # Task 4: All 7 scenario generalization conditions
    for sc in ("low_demand", "normal_demand", "high_demand", "unseen_demand", "emergency", "rain", "fog"):
        assert sc in data["scenario_generalization"]

    # Task 8: All 6 PNG + SVG publication plots exist
    for fig in data["figures"].values():
        assert (ROOT / fig["png"]).is_file()
        assert (ROOT / fig["svg"]).is_file()
