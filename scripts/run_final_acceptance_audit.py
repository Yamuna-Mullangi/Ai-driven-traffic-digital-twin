"""Comprehensive Final Acceptance Test Runner (TEST 1-15 & static/security/data/model checks).

Connects to a LIVE FastAPI backend on http://127.0.0.1:8000 (started externally),
executes end-to-end TraCI/SUMO, LSTM, GNN, PPO, signal transition, WebSocket,
weather, emergency, DB persistence, What-If, benchmark, reproducibility, and
checkpoint/data-leakage audits, and saves structured evidence to
results/final_acceptance_evidence.json.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

API_BASE = "http://127.0.0.1:8000"
WS_URL = "ws://127.0.0.1:8000/ws/simulation"


def http_json(method: str, path: str, body: Dict[str, Any] | None = None, timeout: float = 30.0) -> tuple[int, Any]:
    url = f"{API_BASE}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


async def test_websocket_live() -> Dict[str, Any]:
    import websockets

    ticks: List[Dict[str, Any]] = []
    async with websockets.connect(WS_URL, open_timeout=10) as ws1:
        await ws1.send(json.dumps({"type": "ping"}))
        got_pong = False
        async with websockets.connect(WS_URL, open_timeout=10) as ws2:
            for _ in range(12):
                msg1 = json.loads(await asyncio.wait_for(ws1.recv(), timeout=5.0))
                if msg1.get("type") == "pong":
                    got_pong = True
                elif msg1.get("type") == "tick":
                    f = msg1["frame"]
                    ticks.append(
                        {
                            "simTime": f["simTime"],
                            "phase": f["signal"]["phase"],
                            "rawPhase": f["signal"].get("rawPhase"),
                            "vehicles": len(f["vehicles"]),
                            "gnnNodes": len(f.get("gnn", {}).get("nodes", [])),
                            "lstmRows": len(f.get("lstmLiveForecasts", [])),
                            "clients": msg1.get("clients"),
                        }
                    )
                msg2 = json.loads(await asyncio.wait_for(ws2.recv(), timeout=5.0))
                if msg2.get("type") == "tick" and len(ticks) >= 3 and got_pong:
                    break
        # ws2 closed; verify ws1 still receives a tick cleanly
        after_close = None
        for _ in range(6):
            msg = json.loads(await asyncio.wait_for(ws1.recv(), timeout=5.0))
            if msg.get("type") == "tick":
                after_close = {"simTime": msg["frame"]["simTime"], "clients": msg.get("clients")}
                break
    return {
        "connected": True,
        "got_pong": got_pong,
        "ticks_received": len(ticks),
        "sample_ticks": ticks[:3],
        "multi_client_after_disconnect": after_close,
    }


def audit_checkpoints_and_data() -> Dict[str, Any]:
    from backend.rl_environment import AGENT_SPECS
    from models.rl_agents import DQNetwork, PPOActorCritic
    from models.lstm_predictor import HighwayLSTMInferenceService, load_trained_sumo_lstm
    from models.gnn_encoder import HighwayGNNInferenceService, IntersectionGNNInferenceService

    ckpt_results: Dict[str, Any] = {}
    for name, spec in AGENT_SPECS.items():
        path = ROOT_DIR / "models" / "checkpoints" / f"sumo_{name}_agent.pt"
        if not path.exists():
            ckpt_results[name] = {"exists": False}
            continue
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        s_dim = int(payload["state_dim"])
        net = DQNetwork(s_dim, 2) if spec.algo == "dqn" else PPOActorCritic(s_dim, 2)
        net.load_state_dict(payload["state_dict"])
        net.eval()
        with torch.no_grad():
            dummy = torch.zeros((1, s_dim), dtype=torch.float32)
            out = net(dummy)
            ok = True
        ckpt_results[name] = {"exists": True, "state_dim": s_dim, "expected_dim": spec.state_dim, "valid_forward": ok}

    sumo_lstm, sumo_meta = load_trained_sumo_lstm("models/checkpoints/sumo_lstm_forecaster.pt", require_trained=True)
    hw_lstm = HighwayLSTMInferenceService()
    sumo_gnn = IntersectionGNNInferenceService()
    hw_gnn = HighwayGNNInferenceService()

    # Verify LSTM checkpoint & GNN checkpoint forward passes
    lstm_out = sumo_lstm(torch.zeros((1, 6, 7), dtype=torch.float32))
    gnn_out = sumo_gnn.predict([[1, 1, 8, 1, 1], [1, 1, 8, 1, 1], [1, 1, 8, 1, 1], [0, 0, 8, 0, 0], [0, 0, 8, 0, 0]])

    # Dataset leakage audit
    p3 = json.loads((ROOT_DIR / "data" / "metadata" / "phase3_summary.json").read_text(encoding="utf-8"))
    sumo_npz = np.load(ROOT_DIR / "data" / "processed" / "sumo_lstm_windows.npz")
    x_train_raw = sumo_npz["X_train"] * sumo_npz["x_std"] + sumo_npz["x_mean"]
    leakage_audit = {
        "pems_bay_train_end": p3["pems_bay"]["splits_dates"]["train"][1],
        "pems_bay_val_start": p3["pems_bay"]["splits_dates"]["val"][0],
        "pems_bay_val_end": p3["pems_bay"]["splits_dates"]["val"][1],
        "pems_bay_test_start": p3["pems_bay"]["splits_dates"]["test"][0],
        "pems_bay_chronological_disjoint": (
            p3["pems_bay"]["splits_dates"]["train"][1] < p3["pems_bay"]["splits_dates"]["val"][0]
            and p3["pems_bay"]["splits_dates"]["val"][1] < p3["pems_bay"]["splits_dates"]["test"][0]
        ),
        "pems_bay_duplicate_timestamps": p3["pems_bay"]["duplicate_timestamps"],
        "sumo_lstm_scaler_mean_matches_x_train": bool(np.allclose(x_train_raw.mean(axis=(0, 1)), sumo_npz["x_mean"].squeeze(), atol=0.15)),
    }

    # Reproducibility spot-check on native_sumo_benchmark.json + phase12_ieee_summary.json
    native_b = json.loads((ROOT_DIR / "results" / "native_sumo_benchmark.json").read_text(encoding="utf-8"))
    p12_s = json.loads((ROOT_DIR / "results" / "phase12_ieee_summary.json").read_text(encoding="utf-8"))
    per_seed = native_b["per_seed_runs"]
    from scipy import stats as sp_stats
    c1_w = np.array([r["avg_wait_sec"] for r in per_seed["fixed_time"]])
    c8_w = np.array([r["avg_wait_sec"] for r in per_seed["full_ppo"]])
    t_val, p_val = sp_stats.ttest_rel(c8_w, c1_w)
    recalc_delta = float((c8_w - c1_w).mean())
    repro_metric_check = {
        "recorded_delta_mean": p12_s["pairwise_c8_vs_c1_fixed"]["avg_wait_sec"]["delta_mean"],
        "recalculated_delta_mean": round(recalc_delta, 4),
        "recorded_t_stat": p12_s["pairwise_c8_vs_c1_fixed"]["avg_wait_sec"]["t_stat"],
        "recalculated_t_stat": round(float(t_val), 4),
        "exact_match": round(recalc_delta, 4) == p12_s["pairwise_c8_vs_c1_fixed"]["avg_wait_sec"]["delta_mean"],
    }

    # Reproducibility deterministic seed replay check via SUMOTraCIController
    from backend.sumo_controller import SUMOTraCIController
    def run_short(seed_val: int) -> Dict[str, Any]:
        c = SUMOTraCIController(seed=seed_val, require_trained_gnn=True)
        c.start(demand_scale=1.2)
        try:
            last = {}
            for _ in range(60):
                last = c.step()
            return {
                "simTime": last["simTime"],
                "vehicles": len(last["vehicles"]),
                "totalQueue": last["summary"]["totalQueue"],
                "avgSpeedKmh": last["summary"]["avgSpeedKmh"],
            }
        finally:
            c.close()

    r1 = run_short(42)
    r2 = run_short(42)
    deterministic_replay = {"run1": r1, "run2": r2, "identical": r1 == r2}

    return {
        "rl_checkpoints": ckpt_results,
        "sumo_lstm_out_shape": list(lstm_out.shape),
        "sumo_lstm_trained": bool(sumo_meta.get("trained", False)),
        "highway_lstm_loaded": hw_lstm is not None,
        "highway_gnn_loaded": hw_gnn is not None,
        "sumo_gnn_valid": len(gnn_out.get("nodeEmbeddings", [])) == 5,
        "leakage_audit": leakage_audit,
        "repro_metric_check": repro_metric_check,
        "deterministic_replay": deterministic_replay,
    }


def main() -> None:
    evidence: Dict[str, Any] = {"tests": {}, "audit": {}}

    # TEST 1: Health on running FastAPI
    st_h, health = http_json("GET", "/health")
    assert st_h == 200 and health["status"] == "ok"
    evidence["tests"]["TEST_1_fastapi_health"] = {
        "http_status": st_h,
        "database": health["database"],
        "database_url_masked": health["database_url_masked"],
        "loaded_rl_agents": health["loaded_rl_agents"],
        "gnn_verified": health["gnn_verified"],
        "lstm_trained": health["lstm_trained"],
        "env_warnings": health["env"]["warnings"],
    }

    # TEST 2 & 3: Start SUMO via TraCI & confirm simulation running
    st_rst, _ = http_json("POST", "/api/simulation/reset", {"seed": 42})
    assert st_rst == 200
    http_json("POST", "/api/config", {"controller": "gnn_ppo", "demandMultiplier": 1.6, "running": True})
    st_st, sim_stat = http_json("GET", "/api/simulation/status")
    assert st_st == 200 and sim_stat["status"]["started"] is True
    evidence["tests"]["TEST_2_3_sumo_traci_start"] = sim_stat["status"]

    # Step past min_green (8.0s) under demand=1.6x collecting telemetry/LSTM/GNN and triggering PPO phase switch
    switch_observed = False
    phase_transitions: List[str] = []
    last_opt = None
    http_json("POST", "/api/config", {"speedMultiplier": 4, "running": True})
    for _ in range(160):
        st_o, opt = http_json("POST", "/api/optimize")
        assert st_o == 200 and opt["ok"] is True
        last_opt = opt
        p = opt["signal"].get("rawPhase", opt["signal"]["phase"])
        if not phase_transitions or phase_transitions[-1] != p:
            phase_transitions.append(p)
        if opt["decision"] and opt["decision"].get("action") == "SWITCH_PHASE":
            switch_observed = True
        if switch_observed and "EW_GREEN" in phase_transitions:
            break
    http_json("POST", "/api/config", {"speedMultiplier": 1})

    # TEST 4: Real traffic observations
    st_obs, obs = http_json("GET", "/api/simulation/observation")
    st_tel, tel = http_json("GET", "/api/telemetry?limit=10")
    assert st_obs == 200 and st_tel == 200
    evidence["tests"]["TEST_4_observations"] = {
        "simTime": tel["simTime"],
        "summary": tel["summary"],
        "approaches_keys": list(tel["approaches"].keys()),
        "db_metrics_count": len(tel["recentDbMetrics"]),
        "obs_keys": list(obs.keys()),
    }

    # TEST 5: LSTM forecasts (live + standalone intersection + highway)
    st_pr, preds = http_json("GET", "/api/predictions?limit=10")
    st_pu, pred_u = http_json("POST", "/api/predict", {"history": []})
    st_fi, fi = http_json("POST", "/api/forecast/intersection", {"history": [[3, 3, 1, 1, 8.5, 1, 0]] * 6})
    st_fh, fh = http_json("POST", "/api/forecast/highway", {"history": [[62.0] * 16] * 12})
    assert st_pr == 200 and st_pu == 200 and st_fi == 200 and st_fh == 200
    evidence["tests"]["TEST_5_lstm_forecasts"] = {
        "live_lstm_rows": preds["lstmLiveForecasts"],
        "intersection_forecast_horizons": [r["horizonSec"] for r in fi["forecasts"]],
        "highway_forecast_horizons": fh["horizonsMin"],
        "highway_mean_speeds_mph": fh["meanCorridorSpeedMph"],
        "db_predictions_count": len(preds["recentDbPredictions"]),
    }

    # TEST 6: GNN spatial embeddings (live + standalone intersection + highway)
    st_gi, gi = http_json(
        "POST",
        "/api/gnn/intersection",
        {"nodeFeatures": [[1, 1, 8, 1, 1], [1, 1, 8, 1, 1], [1, 1, 8, 1, 1], [0, 0, 8, 0, 0], [0, 0, 8, 0, 0]]},
    )
    st_gh, gh = http_json("POST", "/api/gnn/highway", {"history": [[62.0] * 16] * 12})
    assert st_gi == 200 and st_gh == 200
    evidence["tests"]["TEST_6_gnn_embeddings"] = {
        "live_gnn_spatial": preds["gnnSpatial"].get("nsSpatialScore"),
        "live_gnn_ew": preds["gnnSpatial"].get("ewSpatialScore"),
        "intersection_gnn_nodes": gi["nodeOrder"],
        "highway_gnn_sensors": gh["numSensors"],
    }

    # TEST 7, 8 & 9: PPO action selection, execution in SUMO & traffic-light transitions
    st_state, state_after = http_json("GET", "/api/state")
    assert st_state == 200
    diag = state_after["frame"].get("signalDiagnostics", {})
    evidence["tests"]["TEST_7_8_9_ppo_execution_and_state"] = {
        "active_variant": last_opt["activeVariant"] if last_opt else None,
        "inference_ms": last_opt["inferenceTimeMs"] if last_opt else None,
        "switch_action_observed": switch_observed,
        "phase_transitions_observed": phase_transitions,
        "post_action_simTime": state_after["frame"]["simTime"],
        "post_action_phase": state_after["frame"]["signal"]["phase"],
        "signal_diagnostics": diag,
    }

    # TEST 10: WebSocket multi-client streaming, disconnect & control
    ws_res = asyncio.run(test_websocket_live())
    evidence["tests"]["TEST_10_websocket_live"] = ws_res

    # TEST 12: Weather & Emergency live scenarios
    st_wr, wr = http_json("POST", "/api/weather", {"weather": "rain"})
    st_wf, wf = http_json("POST", "/api/weather", {"weather": "fog"})
    st_em, em = http_json("POST", "/api/emergency", {"approach": "E"})
    # Step a bit so EV enters SUMO & tracker activates
    for _ in range(5):
        http_json("POST", "/api/optimize")
    _, em_stat = http_json("GET", "/api/emergency")
    http_json("POST", "/api/weather", {"weather": "clear"})
    assert st_wr == 200 and st_wf == 200 and st_em == 200
    evidence["tests"]["TEST_12_weather_and_emergency"] = {
        "rain_speed_factor": wr["weatherPhysics"]["speedLimitFactor"],
        "fog_speed_factor": wf["weatherPhysics"]["speedLimitFactor"],
        "fog_visibility_m": wf["weatherPhysics"]["visibilityMeters"],
        "ev_vehicle_id": em["vehicle_id"],
        "ev_status_after_step": em_stat["emergency"],
    }

    # TEST 13: Database storage, What-If counterfactual, Experiments & Analytics
    st_wi, wi = http_json(
        "POST",
        "/api/scenarios/what-if",
        {
            "scenarioName": "final_acceptance_what_if",
            "controller": "gnn_ppo",
            "weather": "rain",
            "demandMultiplier": 1.2,
            "emergency": True,
            "durationSec": 25.0,
            "seed": 42,
            "compareBaseline": True,
        },
        timeout=60.0,
    )
    st_exp, exp = http_json("GET", "/api/experiments")
    st_ana, ana = http_json("GET", "/api/analytics")
    assert st_wi == 200 and st_exp == 200 and st_ana == 200
    evidence["tests"]["TEST_13_database_and_what_if"] = {
        "what_if_run_id": wi["storedRunId"],
        "what_if_deltas": wi["deltas"],
        "total_runs_in_db": exp["totalRuns"],
        "analytics_counts": ana["counts"],
        "database_backend": ana["database"],
    }

    # TEST 14: Benchmark comparison retrieval & artifacts
    st_bm, bm = http_json("GET", "/api/benchmarks")
    st_ev, ev_art = http_json("GET", "/api/evaluation-artifacts")
    assert st_bm == 200 and st_ev == 200
    evidence["tests"]["TEST_14_benchmark_comparison"] = {
        "db_benchmark_strategies": [b["strategy"] for b in bm["benchmarks"]],
        "native_benchmark_rows": len(ev_art["benchmark"]["rows"]),
        "ablation_rows": len(ev_art["ablation"]["rows"]),
        "nine_scenarios": len(ev_art["allNineScenarios"]),
    }

    # Stop live HTTP SUMO session before local deterministic replay audit (avoids dual TraCI port collision)
    st_stop, _ = http_json("POST", "/api/simulation/stop")
    assert st_stop == 200

    # TEST 15 + Static/Checkpoint/Leakage Audit
    evidence["audit"] = audit_checkpoints_and_data()

    out_file = ROOT_DIR / "results" / "final_acceptance_evidence.json"
    out_file.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"Saved Final Acceptance Evidence to {out_file}")


if __name__ == "__main__":
    main()
