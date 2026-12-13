"""Phase 10 tests: FastAPI endpoints, multi-client non-blocking WebSocket, DB migrations, transactions, and secret masking."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.database import (
    SchemaMigration,
    SessionLocal,
    SimulationRun,
    db_transaction,
    init_db,
    mask_database_url,
    validate_environment,
)
from backend.main import app


def test_secret_masking_and_env_validation(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://nexustwin:TopSecretPass99!@localhost:5432/nexustwin")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeSecretKey12345")
    masked = mask_database_url("postgresql://nexustwin:TopSecretPass99!@localhost:5432/nexustwin")
    assert "TopSecretPass99!" not in masked
    assert "***" in masked

    env = validate_environment()
    assert "TopSecretPass99!" not in str(env)
    assert "AIzaFakeSecretKey12345" not in str(env)
    assert env["gemini_api_key_status"] == "configured_redacted"


def test_migrations_and_transaction_rollback():
    init_db()
    with SessionLocal() as db:
        versions = {r.version for r in db.query(SchemaMigration).all()}
        before_count = db.query(SimulationRun).count()
    assert "v1_core_simulation_tables" in versions
    assert "v2_phase10_telemetry_predictions_configs_benchmarks" in versions

    with pytest.raises(RuntimeError):
        with db_transaction() as db:
            db.add(
                SimulationRun(
                    scenario_name="rollback_should_not_persist",
                    controller="ppo",
                    weather="clear",
                    seed=999,
                    duration_sec=10.0,
                    avg_waiting_time_sec=1.0,
                    avg_queue_length=1.0,
                    avg_speed_kmh=30.0,
                    throughput_vehicles=1,
                    total_co2_kg=0.1,
                    total_fuel_l=0.05,
                    config_json={},
                )
            )
            raise RuntimeError("forced failure for rollback verification")

    with SessionLocal() as db:
        after_count = db.query(SimulationRun).count()
        ghost = db.query(SimulationRun).filter(SimulationRun.scenario_name == "rollback_should_not_persist").first()
    assert after_count == before_count
    assert ghost is None


def test_phase10_rest_endpoints_and_what_if():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        hj = h.json()
        assert hj["status"] == "ok"
        assert "env" in hj
        assert "***" not in hj.get("database_url_masked", "") or hj["database"] == "postgresql"

        assert client.post("/api/simulation/start", json={"seed": 42, "weather": "clear"}).status_code == 200
        assert client.post("/api/weather", json={"weather": "fog"}).status_code == 200
        wg = client.get("/api/weather").json()
        assert wg["weather"] == "fog"
        assert wg["weatherPhysics"]["speedLimitFactor"] < 0.7
        assert wg["weatherPhysics"]["visibilityMeters"] < 1000.0

        em = client.post("/api/emergency", json={"approach": "N"}).json()
        assert em["vehicle_id"]
        assert client.get("/api/emergency").status_code == 200

        opt = client.post("/api/optimize").json()
        assert opt["ok"] is True
        assert "decision" in opt

        tel = client.get("/api/telemetry").json()
        assert "summary" in tel and "approaches" in tel

        preds = client.get("/api/predictions").json()
        assert "lstmLiveForecasts" in preds and "gnnSpatial" in preds

        pred_u = client.post("/api/predict").json()
        assert "lstm" in pred_u and "gnn" in pred_u

        wi = client.post(
            "/api/scenarios/what-if",
            json={
                "scenarioName": "pytest_what_if",
                "controller": "gnn_ppo",
                "weather": "rain",
                "demandMultiplier": 1.0,
                "emergency": False,
                "durationSec": 12.0,
                "seed": 42,
                "compareBaseline": True,
            },
        ).json()
        assert wi["ok"] is True
        assert wi["storedRunId"] is not None
        assert wi["baseline"] is not None

        bench = client.get("/api/benchmarks").json()
        assert bench["count"] >= 1

        ana = client.get("/api/analytics").json()
        assert ana["counts"]["simulation_runs"] >= 1

        assert client.post("/api/simulation/stop").status_code == 200


def test_websocket_multiclient_disconnect_and_reconnect():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/simulation") as ws1:
            with client.websocket_connect("/ws/simulation") as ws2:
                m1 = ws1.receive_json()
                m2 = ws2.receive_json()
                assert m1["type"] == "tick" and "frame" in m1
                assert m2["type"] == "tick" and "frame" in m2

                # Send config command via ws2 while ws1 disconnects
                ws1.close()
                ws2.send_json({"type": "config", "patch": {"weather": "rain"}})
                saw_ack = False
                saw_tick = False
                for _ in range(8):
                    msg = ws2.receive_json()
                    if msg.get("type") == "ack" and msg.get("action") == "config":
                        saw_ack = True
                    elif msg.get("type") == "tick":
                        saw_tick = True
                    if saw_ack and saw_tick:
                        break
                assert saw_ack and saw_tick

        # Reconnect new client cleanly after disconnect
        with client.websocket_connect("/ws/simulation") as ws3:
            m3 = ws3.receive_json()
            assert m3["type"] == "tick" and m3["clients"] >= 1

        client.post("/api/simulation/stop")
