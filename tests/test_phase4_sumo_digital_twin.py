"""Phase 4 comprehensive pytest suite for SUMO Digital Twin + TraCI + Lifecycle API."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sumolib
import traci
from fastapi.testclient import TestClient

from backend.main import app, service
from backend.sumo_controller import (
    PHASE_ALL_RED_TO_EW,
    PHASE_EW_GREEN,
    PHASE_NS_GREEN,
    PHASE_NS_YELLOW,
    SUMOTraCIController,
)


def test_sumo_network_and_routes_integrity() -> None:
    net = sumolib.net.readNet(str(ROOT / "sumo" / "intersection.net.xml"))
    edge_ids = sorted(e.getID() for e in net.getEdges())
    assert edge_ids == [
        "E_in", "E_out", "N_in", "N_out", "S_in", "S_out", "W_in", "W_out"
    ]
    node_ids = sorted(n.getID() for n in net.getNodes())
    assert node_ids == ["E1", "J0", "N1", "S1", "W1"]

    tls = net.getTrafficLights()
    assert [t.getID() for t in tls] == ["J0"]
    assert len(tls[0].getConnections()) == 20

    grid_net = sumolib.net.readNet(str(ROOT / "sumo" / "grid_2x2.net.xml"))
    assert len(grid_net.getTrafficLights()) == 4

    rou_tree = ET.parse(ROOT / "sumo" / "intersection.rou.xml")
    assert [el.attrib["id"] for el in rou_tree.findall("vType")] == ["car", "bus", "emergency"]
    assert [el.attrib["id"] for el in rou_tree.findall("route")] == ["r_NS", "r_SN", "r_EW", "r_WE"]
    assert len(rou_tree.findall("flow")) == 6


def test_sumo_traci_insert_step_metrics_observation_and_clean_shutdown() -> None:
    ctrl = SUMOTraCIController(seed=42, require_trained_gnn=False)
    ctrl.start(demand_scale=1.0)
    try:
        assert ctrl.started is True
        st_init = ctrl.status()
        assert st_init["tls_id"] == "J0"
        assert st_init["min_green_sec"] == 8.0
        assert st_init["max_green_sec"] == 45.0
        assert st_init["yellow_sec"] == 3.0
        assert st_init["all_red_sec"] == 1.0

        # Step 4s, insert explicit vehicle via TraCI, continue stepping
        for _ in range(40):
            ctrl.step()
        traci.vehicle.add(
            vehID="phase4_test_vehicle",
            routeID="r_NS",
            typeID="car",
            depart="now",
            departLane="best",
        )

        saw_inserted_vehicle = False
        frame = {}
        for _ in range(100):  # +10s (total 14s)
            frame = ctrl.step()
            if any(v["id"] == "phase4_test_vehicle" for v in frame["vehicles"]):
                saw_inserted_vehicle = True

        assert saw_inserted_vehicle is True
        assert frame["engineSource"] == "external_sumo_traci"
        assert frame["summary"]["activeVehicles"] > 0
        assert frame["emissions"]["co2RateGps"] > 0.0
        assert frame["emissions"]["fuelRateMlps"] > 0.0
        for d in ("N", "S", "E", "W"):
            assert "count" in frame["approaches"][d]
            assert "queueLength" in frame["approaches"][d]
            assert "avgSpeedKmh" in frame["approaches"][d]
            assert "avgWaitingTimeSec" in frame["approaches"][d]

        # Test safety transition NS_GREEN -> NS_YELLOW -> ALL_RED_TO_EW -> EW_GREEN
        assert ctrl.can_switch_phase() is True
        assert ctrl.request_phase_switch() is True
        assert ctrl.phase_state == PHASE_NS_YELLOW
        for _ in range(30):
            ctrl.step()
        assert ctrl.phase_state == PHASE_ALL_RED_TO_EW
        for _ in range(10):
            ctrl.step()
        assert ctrl.phase_state == PHASE_EW_GREEN

        # Test structured AI observation collector
        obs = ctrl.get_observation([0.35, 0.30, 0.28, 0.25])
        assert obs["engineSource"] == "external_sumo_traci"
        assert len(obs["observationVector18d"]) == 18
        assert len(obs["gnnSpatialVector"]) == 4
        assert len(obs["graphNodeFeatures"]) == 5
        assert all(len(row) == 5 for row in obs["graphNodeFeatures"])
    finally:
        ctrl.stop()

    assert ctrl.started is False
    st_stopped = ctrl.status()
    assert st_stopped["started"] is False
    # Calling stop() twice must be safe and idempotent
    ctrl.stop()
    assert ctrl.started is False


def test_deterministic_seed_reproducibility() -> None:
    def run_short(seed: int) -> dict:
        c = SUMOTraCIController(seed=seed, require_trained_gnn=False)
        c.start(demand_scale=1.0)
        try:
            frame = {}
            for _ in range(250):  # 25.0s
                frame = c.step()
            return {
                "active": frame["summary"]["activeVehicles"],
                "throughput": frame["summary"]["throughputTotal"],
                "co2": frame["emissions"]["cumulativeCo2Kg"],
                "counts": {d: frame["approaches"][d]["count"] for d in ("N", "S", "E", "W")},
                "queues": {d: frame["approaches"][d]["queueLength"] for d in ("N", "S", "E", "W")},
            }
        finally:
            c.stop()

    r1 = run_short(42)
    r2 = run_short(42)
    assert r1 == r2


def test_phase4_fastapi_simulation_lifecycle_endpoints() -> None:
    try:
        with TestClient(app) as client:
            start_res = client.post(
                "/api/simulation/start",
                json={"seed": 42, "weather": "clear", "demandMultiplier": 1.0},
            )
            assert start_res.status_code == 200
            start_json = start_res.json()
            assert start_json["ok"] is True
            assert start_json["status"]["started"] is True

            status_res = client.get("/api/simulation/status")
            assert status_res.status_code == 200
            assert status_res.json()["status"]["started"] is True
            assert status_res.json()["status"]["tls_id"] == "J0"

            obs_res = client.get("/api/simulation/observation")
            assert obs_res.status_code == 200
            obs_json = obs_res.json()
            assert obs_json["engineSource"] == "external_sumo_traci"
            assert len(obs_json["observationVector18d"]) == 18

            reset_res = client.post(
                "/api/simulation/reset",
                json={"seed": 7},
            )
            assert reset_res.status_code == 200
            assert reset_res.json()["ok"] is True
            assert reset_res.json()["status"]["seed"] == 7
            assert reset_res.json()["status"]["started"] is True

            stop_res = client.post("/api/simulation/stop")
            assert stop_res.status_code == 200
            assert stop_res.json()["ok"] is True
            assert stop_res.json()["status"]["started"] is False
    finally:
        service.controller.stop()
