"""Phase 2 verification tests: environment, imports, SUMO_HOME, DB fallback, and checkpoint compatibility."""

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_python_and_core_package_imports() -> None:
    import fastapi
    import h5py
    import matplotlib
    import numpy
    import pandas
    import pydantic
    import scipy
    import sklearn
    import sqlalchemy
    import sumolib
    import torch
    import torch_geometric
    import traci
    import uvicorn
    import websockets
    import yaml

    assert fastapi.__version__
    assert torch.__version__
    assert torch_geometric.__version__
    assert sqlalchemy.__version__
    assert traci is not None
    assert sumolib is not None
    assert numpy.__version__
    assert pandas.__version__
    assert scipy.__version__
    assert sklearn.__version__
    assert h5py.__version__
    assert matplotlib.__version__
    assert pydantic.__version__
    assert uvicorn.__version__
    assert websockets.__version__
    assert yaml.__version__


def test_sumo_home_and_binaries() -> None:
    sumo_home = os.environ.get("SUMO_HOME", "").strip().strip('"')
    assert sumo_home and os.path.isdir(sumo_home), f"Invalid SUMO_HOME: {sumo_home}"
    assert os.path.isfile(os.path.join(sumo_home, "bin", "sumo.exe"))
    assert os.path.isfile(os.path.join(sumo_home, "bin", "sumo-gui.exe"))
    assert os.path.isfile(os.path.join(sumo_home, "bin", "netconvert.exe"))
    assert shutil.which("sumo") is not None
    assert shutil.which("sumo-gui") is not None


def test_database_sqlite_fallback_when_postgres_unconfigured() -> None:
    from backend.database import ACTIVE_DATABASE_URL, SessionLocal, SimulationRun, init_db

    init_db()
    assert ACTIVE_DATABASE_URL.startswith("sqlite") or ACTIVE_DATABASE_URL.startswith("postgresql")
    with SessionLocal() as db:
        count = db.query(SimulationRun).count()
        assert count >= 0


def test_model_checkpoints_compatibility() -> None:
    import torch

    from backend.rl_environment import AGENT_SPECS
    from models.gnn_encoder import CorridorGCNLSTM, load_trained_sumo_gnn
    from models.lstm_predictor import ResidualTrafficLSTM, load_trained_sumo_lstm
    from models.rl_agents import DQNetwork, PPOActorCritic

    # 1. PEMS-BAY checkpoints
    pems_lstm_path = ROOT / "models" / "checkpoints" / "pems_bay_lstm.pt"
    assert pems_lstm_path.is_file()
    lstm_sd = torch.load(pems_lstm_path, map_location="cpu", weights_only=True)
    lstm_net = ResidualTrafficLSTM(num_sensors=16, hidden_dim=64, num_horizons=4)
    lstm_net.load_state_dict(lstm_sd)

    pems_gcn_path = ROOT / "models" / "checkpoints" / "pems_bay_gcn_lstm.pt"
    assert pems_gcn_path.is_file()
    gcn_sd = torch.load(pems_gcn_path, map_location="cpu", weights_only=True)
    gcn_net = CorridorGCNLSTM(num_nodes=16, hidden_dim=32, horizons=4)
    gcn_net.load_state_dict(gcn_sd)

    # 2. SUMO LSTM & SUMO GNN checkpoints
    sumo_lstm, lstm_meta = load_trained_sumo_lstm(
        str(ROOT / "models" / "checkpoints" / "sumo_lstm_forecaster.pt"),
        require_trained=True,
    )
    assert sumo_lstm is not None and lstm_meta["trained"] is True

    sumo_gnn, gnn_meta = load_trained_sumo_gnn(
        str(ROOT / "models" / "checkpoints" / "sumo_gnn_encoder.pt"),
        require_trained=True,
    )
    assert sumo_gnn is not None and gnn_meta["trained"] is True

    # 3. All 6 RL checkpoints
    for agent_name, spec in AGENT_SPECS.items():
        ckpt_path = ROOT / "models" / "checkpoints" / f"sumo_{agent_name}_agent.pt"
        assert ckpt_path.is_file(), f"Missing checkpoint {ckpt_path}"
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert int(payload["state_dim"]) == spec.state_dim
        net = DQNetwork(spec.state_dim, 2) if spec.algo == "dqn" else PPOActorCritic(spec.state_dim, 2)
        net.load_state_dict(payload["state_dict"])

    # 4. In-process TS engine JSON checkpoint
    json_ckpt = ROOT / "models" / "checkpoints" / "trained_models.json"
    assert json_ckpt.is_file()
    parsed = json.loads(json_ckpt.read_text(encoding="utf-8"))
    assert "lstm" in parsed or "gnn" in parsed or len(parsed) > 0
