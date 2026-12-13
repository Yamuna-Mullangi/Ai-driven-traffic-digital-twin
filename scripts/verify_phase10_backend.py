"""Phase 10 verification script: tests FastAPI REST routes, multi-client WebSockets, DB persistence, and secret masking.

Outputs structured evidence to results/phase10_backend_evidence.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient

from backend.database import SchemaMigration, SessionLocal, db_transaction, mask_database_url, validate_environment
from backend.main import app


def main() -> None:
    evidence = {
        "env_validation": validate_environment(),
        "mask_check": {
            "masked_sample": mask_database_url("postgresql://postgres:my_super_secret_pw@db.example.com:5432/nexustwin"),
            "secret_leaked": False,
        },
        "migrations": [],
        "rest_endpoints": {},
        "websocket_multi_client": {},
        "what_if_scenario": {},
    }
    evidence["mask_check"]["secret_leaked"] = "my_super_secret_pw" in evidence["mask_check"]["masked_sample"]

    with SessionLocal() as db:
        migs = db.query(SchemaMigration).order_by(SchemaMigration.id.asc()).all()
        evidence["migrations"] = [{"version": m.version, "description": m.description} for m in migs]

    with TestClient(app) as client:
        # 1. Health & startup checks
        r_health = client.get("/health")
        assert r_health.status_code == 200
        evidence["rest_endpoints"]["/health"] = r_health.json()

        # 2. Simulation start / status / observation
        r_start = client.post("/api/simulation/start", json={"seed": 42, "weather": "clear", "demandMultiplier": 1.0})
        assert r_start.status_code == 200
        r_status = client.get("/api/simulation/status")
        assert r_status.status_code == 200
        r_obs = client.get("/api/simulation/observation")
        assert r_obs.status_code == 200
        evidence["rest_endpoints"]["/api/simulation/status"] = {
            "status_code": r_status.status_code,
            "sumo_started": r_status.json()["status"]["started"],
            "obs_dim": len(r_obs.json().get("state_vector", [])),
        }

        # 3. Weather & Emergency
        r_w = client.post("/api/weather", json={"weather": "rain"})
        assert r_w.status_code == 200
        r_wg = client.get("/api/weather")
        assert r_wg.status_code == 200 and r_wg.json()["weather"] == "rain"
        r_em = client.post("/api/emergency", json={"approach": "E"})
        assert r_em.status_code == 200 and r_em.json()["vehicle_id"]
        evidence["rest_endpoints"]["/api/weather"] = r_wg.json()
        evidence["rest_endpoints"]["/api/emergency"] = {"vehicle_id": r_em.json()["vehicle_id"]}

        # 4. Optimize + Telemetry + Predictions + Unified Predict
        r_opt = client.post("/api/optimize")
        assert r_opt.status_code == 200
        opt_json = r_opt.json()
        evidence["rest_endpoints"]["/api/optimize"] = {
            "activeVariant": opt_json["activeVariant"],
            "inferenceTimeMs": opt_json["inferenceTimeMs"],
            "simTime": opt_json["simTime"],
        }

        # Force >2s of sim ticks so DB telemetry & predictions flush cleanly
        for _ in range(25):
            r_opt = client.post("/api/optimize")
        r_tel = client.get("/api/telemetry")
        r_preds = client.get("/api/predictions")
        r_pred_u = client.post("/api/predict")
        assert r_tel.status_code == 200 and r_preds.status_code == 200 and r_pred_u.status_code == 200
        evidence["rest_endpoints"]["/api/telemetry"] = {
            "history_len": len(r_tel.json()["history"]),
            "db_metrics_count": len(r_tel.json()["recentDbMetrics"]),
            "simTime": r_tel.json()["simTime"],
        }
        evidence["rest_endpoints"]["/api/predictions"] = {
            "live_rows": len(r_preds.json()["lstmLiveForecasts"]),
            "db_predictions_count": len(r_preds.json()["recentDbPredictions"]),
        }

        # 5. Multi-client WebSocket test (2 concurrent clients, client 1 disconnect, client 2 continues, then reconnect)
        c1_ticks = []
        c2_ticks = []
        with client.websocket_connect("/ws/simulation") as ws1:
            with client.websocket_connect("/ws/simulation") as ws2:
                ws1.send_json({"type": "ping"})
                # Drain until both clients get tick frames & ws1 receives pong
                got_pong = False
                for _ in range(8):
                    msg1 = ws1.receive_json()
                    if msg1.get("type") == "pong":
                        got_pong = True
                    elif msg1.get("type") == "tick":
                        c1_ticks.append(
                            {
                                "simTime": msg1["frame"]["simTime"],
                                "phase": msg1["frame"]["signal"]["phase"],
                                "clients": msg1["clients"],
                                "vehicles": len(msg1["frame"]["vehicles"]),
                            }
                        )
                    msg2 = ws2.receive_json()
                    if msg2.get("type") == "tick":
                        c2_ticks.append(
                            {
                                "simTime": msg2["frame"]["simTime"],
                                "phase": msg2["frame"]["signal"]["phase"],
                                "clients": msg2["clients"],
                            }
                        )
                    if len(c1_ticks) >= 3 and len(c2_ticks) >= 3 and got_pong:
                        break
                assert got_pong and len(c1_ticks) >= 2 and len(c2_ticks) >= 2
                # Send config command via ws2
                ws2.send_json({"type": "config", "patch": {"weather": "clear"}})
                ack_seen = False
                post_disconnect_ticks = []
                # Disconnect ws1 while ws2 continues streaming!
                ws1.close()
                for _ in range(8):
                    m = ws2.receive_json()
                    if m.get("type") == "ack" and m.get("action") == "config":
                        ack_seen = True
                    elif m.get("type") == "tick":
                        post_disconnect_ticks.append(
                            {"simTime": m["frame"]["simTime"], "clients": m["clients"]}
                        )
                    if ack_seen and len(post_disconnect_ticks) >= 2:
                        break
                assert ack_seen and len(post_disconnect_ticks) >= 2

        # Reconnect fresh client after all previous disconnected
        reconnect_ticks = []
        with client.websocket_connect("/ws/simulation") as ws3:
            for _ in range(4):
                m = ws3.receive_json()
                if m.get("type") == "tick":
                    reconnect_ticks.append({"simTime": m["frame"]["simTime"], "clients": m["clients"]})
                    if len(reconnect_ticks) >= 2:
                        break
        assert len(reconnect_ticks) >= 2

        evidence["websocket_multi_client"] = {
            "client1_ticks": c1_ticks,
            "client2_concurrent_ticks": c2_ticks,
            "client2_after_client1_disconnect": post_disconnect_ticks,
            "reconnect_client3_ticks": reconnect_ticks,
            "config_ack_over_ws": ack_seen,
        }

        # 6. What-If scenario (short 15s SUMO counterfactual vs fixed_time baseline)
        r_wi = client.post(
            "/api/scenarios/what-if",
            json={
                "scenarioName": "phase10_verify_rain_peak",
                "controller": "gnn_ppo",
                "weather": "rain",
                "demandMultiplier": 1.2,
                "emergency": True,
                "durationSec": 35.0,
                "seed": 42,
                "compareBaseline": True,
            },
        )
        assert r_wi.status_code == 200
        evidence["what_if_scenario"] = r_wi.json()

        # 7. Experiments, Benchmarks, Analytics
        r_exp_post = client.post(
            "/api/experiments",
            json={
                "scenario_name": "phase10_manual_record",
                "controller": "full_ppo",
                "weather": "clear",
                "seed": 42,
                "duration_sec": 30.0,
                "avg_waiting_time_sec": 1.15,
                "avg_queue_length": 3.2,
                "avg_speed_kmh": 34.5,
                "throughput_vehicles": 25,
                "total_co2_kg": 1.9,
                "total_fuel_l": 0.82,
            },
        )
        assert r_exp_post.status_code == 200
        r_exp = client.get("/api/experiments")
        r_bench = client.get("/api/benchmarks")
        r_ana = client.get("/api/analytics")
        assert r_exp.status_code == 200 and r_bench.status_code == 200 and r_ana.status_code == 200
        evidence["rest_endpoints"]["/api/experiments"] = {
            "totalRuns": r_exp.json()["totalRuns"],
            "created_id": r_exp_post.json()["id"],
        }
        evidence["rest_endpoints"]["/api/benchmarks"] = {"count": r_bench.json()["count"]}
        evidence["rest_endpoints"]["/api/analytics"] = r_ana.json()["counts"]

        # 8. Stop cleanly
        r_stop = client.post("/api/simulation/stop")
        assert r_stop.status_code == 200 and not r_stop.json()["status"]["started"]

    out_path = ROOT_DIR / "results" / "phase10_backend_evidence.json"
    out_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"Saved Phase 10 verification evidence to {out_path}")


if __name__ == "__main__":
    main()
