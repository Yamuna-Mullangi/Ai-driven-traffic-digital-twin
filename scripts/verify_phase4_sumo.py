"""Phase 4 verification script for Eclipse SUMO Digital Twin + TraCI + FastAPI lifecycle.

Validates SUMO networks & routes, captures sumo-gui screenshots (with fallback
verification), runs a 180s seeded SUMO session with explicit vehicle insertion
and structured TrafficStateCollector inspection, generates telemetry CSV and plots,
and records FastAPI simulation lifecycle API evidence.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sumolib
import traci
from fastapi.testclient import TestClient

from backend.main import app, service
from backend.sumo_controller import (
    PHASE_EW_GREEN,
    PHASE_NS_GREEN,
    SUMOTraCIController,
)


def validate_networks_and_routes() -> Dict[str, Any]:
    net_path = ROOT / "sumo" / "intersection.net.xml"
    grid_path = ROOT / "sumo" / "grid_2x2.net.xml"
    rou_path = ROOT / "sumo" / "intersection.rou.xml"
    cfg_path = ROOT / "sumo" / "intersection.sumocfg"

    net = sumolib.net.readNet(str(net_path))
    tls_list = net.getTrafficLights()
    j0 = next((t for t in tls_list if t.getID() == "J0"), None)
    j0_conns = j0.getConnections() if j0 is not None else []

    grid_net = sumolib.net.readNet(str(grid_path))
    grid_tls = [t.getID() for t in grid_net.getTrafficLights()]

    rou_tree = ET.parse(rou_path)
    vtypes = [el.attrib for el in rou_tree.findall("vType")]
    routes = [el.attrib for el in rou_tree.findall("route")]
    flows = [el.attrib for el in rou_tree.findall("flow")]

    cfg_tree = ET.parse(cfg_path)
    time_el = cfg_tree.find(".//time")
    time_cfg = {c.tag: c.attrib.get("value") for c in time_el} if time_el is not None else {}

    return {
        "intersection_net": {
            "path": str(net_path.relative_to(ROOT)),
            "edge_ids": sorted(e.getID() for e in net.getEdges()),
            "node_ids": sorted(n.getID() for n in net.getNodes()),
            "tls_ids": [t.getID() for t in tls_list],
            "j0_controlled_link_count": len(j0_conns),
        },
        "grid_2x2_net": {
            "path": str(grid_path.relative_to(ROOT)),
            "edge_count": len(grid_net.getEdges()),
            "node_count": len(grid_net.getNodes()),
            "tls_ids": sorted(grid_tls),
        },
        "routes": {
            "path": str(rou_path.relative_to(ROOT)),
            "vtypes": [v["id"] for v in vtypes],
            "routes": {r["id"]: r["edges"] for r in routes},
            "flows": flows,
        },
        "sumocfg": time_cfg,
    }


def capture_sumo_gui_screenshots() -> Dict[str, Any]:
    plots_dir = ROOT / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    shot1 = plots_dir / "sumo_gui_ns_green.png"
    shot2 = plots_dir / "sumo_gui_ew_green_rain.png"

    helper_code = r'''
import json, sys, time
from pathlib import Path
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import traci
from backend.sumo_controller import SUMOTraCIController

shot1 = ROOT / "plots" / "sumo_gui_ns_green.png"
shot2 = ROOT / "plots" / "sumo_gui_ew_green_rain.png"
cmd = [
    "sumo-gui", "-c", "sumo/intersection.sumocfg",
    "--seed", "42", "--scale", "1.200",
    "--no-step-log", "true", "--waiting-time-memory", "1000",
    "--start", "--quit-on-end", "--window-size", "1024,720",
]
info = {"attempted": True, "views": [], "screenshots": {}}
ctrl = SUMOTraCIController(use_gui=True, seed=42, require_trained_gnn=False)
try:
    traci.start(cmd)
    ctrl.started = True
    ctrl.tls_len = max(4, len(traci.trafficlight.getRedYellowGreenState(ctrl.tls_id)))
    ctrl._apply_ryg_for_phase()
    ctrl.apply_weather("clear")
    views = list(traci.gui.getIDList())
    info["views"] = views
    view_id = views[0] if views else "View #0"
    try:
        traci.gui.setSchema(view_id, "real world")
        traci.gui.setOffset(view_id, 120.0, 120.0)
        traci.gui.setZoom(view_id, 220.0)
    except Exception:
        pass

    for _ in range(180):
        ctrl.step()
    traci.gui.screenshot(view_id, str(shot1))
    ctrl.step()
    time.sleep(0.25)

    ctrl.apply_weather("rain")
    ctrl.request_phase_switch()
    for _ in range(45):
        frame = ctrl.step()
    info["ew_phase_after_switch"] = frame["signal"]["phase"]
    traci.gui.screenshot(view_id, str(shot2))
    ctrl.step()
    time.sleep(0.25)
finally:
    ctrl.stop()

for name, path in [("ns_green", shot1), ("ew_green_rain", shot2)]:
    info["screenshots"][name] = {
        "path": str(path.relative_to(ROOT)),
        "exists": path.exists(),
        "bytes": path.stat().st_size if path.exists() else 0,
    }
print(json.dumps(info))
'''
    import subprocess
    try:
        proc = subprocess.run(
            [sys.executable, "-c", helper_code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=50,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {
            "attempted": True,
            "returncode": proc.returncode,
            "stderr": proc.stderr[-500:] if proc.stderr else "",
            "screenshots": {
                "ns_green": {"path": str(shot1.relative_to(ROOT)), "exists": shot1.exists(), "bytes": shot1.stat().st_size if shot1.exists() else 0},
                "ew_green_rain": {"path": str(shot2.relative_to(ROOT)), "exists": shot2.exists(), "bytes": shot2.stat().st_size if shot2.exists() else 0},
            },
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "attempted": True,
            "timeout_sec": 35,
            "note": f"sumo-gui subprocess timed out: {exc}",
            "screenshots": {
                "ns_green": {"path": str(shot1.relative_to(ROOT)), "exists": shot1.exists(), "bytes": shot1.stat().st_size if shot1.exists() else 0},
                "ew_green_rain": {"path": str(shot2.relative_to(ROOT)), "exists": shot2.exists(), "bytes": shot2.stat().st_size if shot2.exists() else 0},
            },
        }


def run_telemetry_and_probe_session() -> Dict[str, Any]:
    results_dir = ROOT / "results"
    plots_dir = ROOT / "plots"
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "phase4_sample_telemetry.csv"
    snapshot_plot_path = plots_dir / "phase4_sumo_telemetry_snapshot.png"

    ctrl = SUMOTraCIController(use_gui=False, seed=42, require_trained_gnn=False)
    ctrl.start(demand_scale=1.0)
    rows: List[Dict[str, Any]] = []
    probe_observed: List[Dict[str, Any]] = []
    vehicle_snapshot: List[Dict[str, Any]] = []
    observation_sample: Dict[str, Any] = {}
    safety_events: Dict[str, Any] = {}

    try:
        probe_id = "phase4_probe_car"
        probe_inserted = False
        switched_to_ew = False
        switched_back_ns = False
        weather_applied = False

        for step_idx in range(1, 1801):  # 180.0s at 0.1s/step
            if step_idx == 50 and not probe_inserted:
                traci.vehicle.add(
                    vehID=probe_id,
                    routeID="r_NS",
                    typeID="car",
                    depart="now",
                    departLane="best",
                    departSpeed="max",
                )
                probe_inserted = True

            # Verify safety switch timing at t=25s -> EW_GREEN, and t=95s -> NS_GREEN
            if step_idx == 250 and not switched_to_ew:
                ok = ctrl.request_phase_switch()
                safety_events["switch_1_requested_at_25s"] = ok
                switched_to_ew = True

            if step_idx == 900 and not weather_applied:
                ctrl.apply_weather("rain")
                weather_applied = True

            if step_idx == 950 and not switched_back_ns:
                ok = ctrl.request_phase_switch()
                safety_events["switch_2_requested_at_95s"] = ok
                switched_back_ns = True

            frame = ctrl.step()

            for v in frame["vehicles"]:
                if v["id"] == probe_id and len(probe_observed) < 5 and step_idx % 10 == 0:
                    probe_observed.append(
                        {
                            "sim_time_s": frame["simTime"],
                            "x": v["x"],
                            "z": v["z"],
                            "speed_kmh": round(v["speed"] * 3.6, 2),
                            "lane": v["lane"],
                            "waiting_time_s": v["waitingTime"],
                        }
                    )

            if step_idx == 1200:
                vehicle_snapshot = [dict(v) for v in frame["vehicles"]]
                observation_sample = ctrl.get_observation([0.42, 0.38, 0.35, 0.31])

            if step_idx % 10 == 0:  # 1 Hz logging
                app_d = frame["approaches"]
                summ = frame["summary"]
                emis = frame["emissions"]
                rows.append(
                    {
                        "sim_time_s": round(frame["simTime"], 1),
                        "phase_state": frame["signal"]["phase"],
                        "weather": frame["weather"],
                        "active_vehicles": summ["activeVehicles"],
                        "n_count": app_d["N"]["vehicleCount"],
                        "s_count": app_d["S"]["vehicleCount"],
                        "e_count": app_d["E"]["vehicleCount"],
                        "w_count": app_d["W"]["vehicleCount"],
                        "n_queue": app_d["N"]["queueLength"],
                        "s_queue": app_d["S"]["queueLength"],
                        "e_queue": app_d["E"]["queueLength"],
                        "w_queue": app_d["W"]["queueLength"],
                        "avg_speed_kmh": summ["avgSpeedKmh"],
                        "avg_wait_s": summ["avgWaitingTimeSec"],
                        "avg_travel_time_s": summ["avgTravelTimeSec"],
                        "throughput_total": summ["throughputTotal"],
                        "co2_rate_gps": emis["co2RateGps"],
                        "fuel_rate_mlps": emis["fuelRateMlps"],
                        "cumulative_co2_kg": emis["cumulativeCo2Kg"],
                        "cumulative_fuel_l": emis["cumulativeFuelL"],
                    }
                )

        final_status = ctrl.status()
    finally:
        ctrl.stop()

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Create high-resolution snapshot figure (spatial TraCI positions + 180s time-series)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    ax_map, ax_ts = axes

    # Left: Road corridor geometry + actual TraCI vehicle coordinates at t=120s
    ax_map.axhspan(-7.0, 7.0, color="#2d3748", alpha=0.85, zorder=1)
    ax_map.axvspan(-7.0, 7.0, color="#2d3748", alpha=0.85, zorder=1)
    ax_map.axhline(0, color="#cbd5e1", linestyle="--", linewidth=0.8, alpha=0.6, zorder=2)
    ax_map.axvline(0, color="#cbd5e1", linestyle="--", linewidth=0.8, alpha=0.6, zorder=2)
    for v in vehicle_snapshot:
        color = "#f59e0b" if v["type"] == "bus" else ("#ef4444" if v["type"] == "emergency" else "#38bdf8")
        ax_map.scatter(v["x"], v["z"], s=45, c=color, edgecolors="#0f172a", linewidths=0.6, zorder=4)
    ax_map.set_xlim(-120, 120)
    ax_map.set_ylim(-120, 120)
    ax_map.set_title("SUMO TraCI Vehicle Positions (J0 Centered, t=120s)")
    ax_map.set_xlabel("X (meters from J0)")
    ax_map.set_ylabel("Z/Y (meters from J0)")
    ax_map.grid(True, alpha=0.2)

    # Right: Time series of total queue length, active vehicles, and avg speed
    ts_t = [r["sim_time_s"] for r in rows]
    ts_q = [r["n_queue"] + r["s_queue"] + r["e_queue"] + r["w_queue"] for r in rows]
    ts_act = [r["active_vehicles"] for r in rows]
    ts_spd = [r["avg_speed_kmh"] for r in rows]
    ax_ts.plot(ts_t, ts_act, label="Active Vehicles", color="#2563eb", linewidth=1.8)
    ax_ts.plot(ts_t, ts_q, label="Total Queue Length", color="#dc2626", linewidth=1.8)
    ax_ts.plot(ts_t, ts_spd, label="Avg Speed (km/h)", color="#059669", linewidth=1.6, linestyle="--")
    ax_ts.axvline(90.0, color="#64748b", linestyle=":", linewidth=1.4, label="Weather -> Rain (90s)")
    ax_ts.set_title("180s Closed-Loop SUMO Telemetry (seed=42)")
    ax_ts.set_xlabel("Simulation Time (s)")
    ax_ts.set_ylabel("Count / Speed (km/h)")
    ax_ts.legend(loc="upper left", fontsize=8)
    ax_ts.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(snapshot_plot_path)
    plt.close(fig)

    return {
        "csv_path": str(csv_path.relative_to(ROOT)),
        "csv_rows": len(rows),
        "snapshot_plot_path": str(snapshot_plot_path.relative_to(ROOT)),
        "probe_vehicle_id": "phase4_probe_car",
        "probe_observations": probe_observed,
        "safety_events": safety_events,
        "final_status": final_status,
        "final_row": rows[-1],
        "observation_sample": {
            "engineSource": observation_sample.get("engineSource"),
            "simTime": observation_sample.get("simTime"),
            "observationVector18d_len": len(observation_sample.get("observationVector18d", [])),
            "observationVector18d": observation_sample.get("observationVector18d"),
            "gnnSpatialVector": observation_sample.get("gnnSpatialVector"),
            "metricsSummary": observation_sample.get("metricsSummary"),
            "emissions": observation_sample.get("emissions"),
        },
    }


def collect_fastapi_lifecycle_evidence() -> Dict[str, Any]:
    evidence: Dict[str, Any] = {}
    try:
        with TestClient(app) as client:
            r_start = client.post(
                "/api/simulation/start",
                json={"seed": 42, "weather": "clear", "demandMultiplier": 1.0},
            )
            r_status_1 = client.get("/api/simulation/status")
            r_obs = client.get("/api/simulation/observation")
            r_cfg = client.post(
                "/api/config",
                json={"weather": "rain", "controller": "full_ppo"},
            )
            r_emg = client.post("/api/emergency", json={"approach": "E"})
            r_reset = client.post(
                "/api/simulation/reset",
                json={"seed": 7, "weather": "clear"},
            )
            r_status_2 = client.get("/api/simulation/status")
            r_stop = client.post("/api/simulation/stop")
            r_status_3 = client.get("/api/simulation/status")

            evidence = {
                "start": {
                    "status_code": r_start.status_code,
                    "ok": r_start.json().get("ok"),
                    "sim_status": r_start.json().get("status"),
                },
                "status_running": {
                    "status_code": r_status_1.status_code,
                    "body": r_status_1.json(),
                },
                "observation": {
                    "status_code": r_obs.status_code,
                    "engineSource": r_obs.json().get("engineSource"),
                    "observationVector18d_len": len(r_obs.json().get("observationVector18d", [])),
                    "signal": r_obs.json().get("signal"),
                    "metricsSummary": r_obs.json().get("metricsSummary"),
                },
                "config_update": {
                    "status_code": r_cfg.status_code,
                    "config": r_cfg.json().get("config"),
                },
                "emergency_dispatch": {
                    "status_code": r_emg.status_code,
                    "body": r_emg.json(),
                },
                "reset": {
                    "status_code": r_reset.status_code,
                    "ok": r_reset.json().get("ok"),
                    "sim_status": r_reset.json().get("status"),
                },
                "status_after_reset": {
                    "status_code": r_status_2.status_code,
                    "started": r_status_2.json().get("status", {}).get("started"),
                    "seed": r_status_2.json().get("status", {}).get("seed"),
                },
                "stop": {
                    "status_code": r_stop.status_code,
                    "body": r_stop.json(),
                },
                "status_after_stop": {
                    "status_code": r_status_3.status_code,
                    "started": r_status_3.json().get("status", {}).get("started"),
                },
            }
    finally:
        service.controller.stop()
    return evidence


def main() -> None:
    report: Dict[str, Any] = {}
    print("[1/4] Validating SUMO networks and routes...", flush=True)
    report["network_and_routes"] = validate_networks_and_routes()
    print("[2/4] Capturing sumo-gui screenshots...", flush=True)
    report["sumo_gui_screenshots"] = capture_sumo_gui_screenshots()
    print("[3/4] Running 180s headless SUMO telemetry & probe session...", flush=True)
    report["telemetry_and_probe"] = run_telemetry_and_probe_session()
    print("[4/4] Exercising FastAPI simulation lifecycle endpoints...", flush=True)
    report["fastapi_lifecycle"] = collect_fastapi_lifecycle_evidence()

    out_path = ROOT / "results" / "phase4_api_evidence.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "evidence_file": str(out_path.relative_to(ROOT)),
            "csv_rows": report["telemetry_and_probe"]["csv_rows"],
            "probe_observations_count": len(report["telemetry_and_probe"]["probe_observations"]),
            "gui_screenshots": report["sumo_gui_screenshots"].get("screenshots", {}),
            "final_status_started_after_stop": report["fastapi_lifecycle"]["status_after_stop"]["started"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
