"""Stage 6 integration tests for FastAPI + WebSocket + SUMO TraCI + SQLAlchemy persistence."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from backend.main import app, service


def test_fastapi_rest_and_websocket_closed_loop_sumo() -> None:
    try:
        with TestClient(app) as client:
            # 1. Health endpoint
            h = client.get("/health")
            assert h.status_code == 200
            h_data = h.json()
            assert h_data["status"] == "ok"
            assert h_data["gnn_verified"] is True
            assert h_data["lstm_trained"] is True
            assert len(h_data["loaded_rl_agents"]) >= 6

            # 2. Initial state snapshot
            st = client.get("/api/state")
            assert st.status_code == 200
            st_data = st.json()
            assert st_data["frame"]["engineSource"] == "external_sumo_traci"
            assert len(st_data["frame"]["gnn"]["nodes"]) == 5
            assert len(st_data["frame"]["lstmLiveForecasts"]) == 3

            # 3. Live WebSocket stream (receive multiple closed-loop ticks)
            with client.websocket_connect("/ws/simulation") as ws:
                for _ in range(5):
                    msg = ws.receive_json()
                    assert msg["type"] == "tick"
                    f = msg["frame"]
                    assert f["engineSource"] == "external_sumo_traci"
                    assert "summary" in f
                    assert "approaches" in f
                    assert "emissions" in f

            # 4. Update config (weather + controller) & dispatch emergency
            cfg_res = client.post(
                "/api/config",
                json={"weather": "rain", "controller": "gnn_ppo"},
            )
            assert cfg_res.status_code == 200
            assert cfg_res.json()["config"]["weather"] == "rain"

            ev_res = client.post("/api/emergency", json={"approach": "E"})
            assert ev_res.status_code == 200
            assert ev_res.json()["vehicle_id"].startswith("EV-")

            # 5. Experiments DB endpoint
            exp_res = client.get("/api/experiments")
            assert exp_res.status_code == 200
            assert "runs" in exp_res.json()
    finally:
        service.controller.close()
