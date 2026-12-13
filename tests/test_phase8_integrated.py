"""Phase 8 verification tests for Integrated LSTM-GNN-PPO Controller & Ablations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from backend.main import app, service
from backend.rl_environment import IntegratedLSTMGNNPPOController, resolve_ablation_variant
from backend.sumo_controller import SUMOTraCIController


def test_state_decomposition_and_ablation_switch_routing() -> None:
    assert resolve_ablation_variant(False, False, False, False) == "ppo"
    assert resolve_ablation_variant(True, False, False, False) == "lstm_ppo"
    assert resolve_ablation_variant(False, True, False, False) == "gnn_ppo"
    assert resolve_ablation_variant(True, True, False, False) == "lstm_gnn_ppo"
    assert resolve_ablation_variant(True, True, True, True) == "full_ppo"

    ctrl = SUMOTraCIController(seed=42, require_trained_gnn=True)
    ctrl.start()
    try:
        frame = ctrl.step()
        # Full 18-D S(t) = [X(t), L(t), G(t), W(t), E(t)]
        ic_full = IntegratedLSTMGNNPPOController(True, True, True, True, require_trained_encoders=True)
        obs = ic_full.observe(frame, push_lstm=True)
        assert obs["variant"] == "full_ppo"
        assert obs["state_dim"] == 18
        assert len(obs["X_t"]) == 7
        assert len(obs["L_t"]) == 4
        assert len(obs["G_t"]) == 4
        assert len(obs["W_t"]) == 1
        assert len(obs["E_t"]) == 2
        assert len(obs["S_t"]) == 18
        assert obs["intended_models"]["lstm_active"] is True
        assert obs["intended_models"]["gnn_active"] is True
        assert obs["intended_models"]["ppo_input_dim"] == 18

        # Ablation: PPO without LSTM/GNN -> 7-D
        ic_base = IntegratedLSTMGNNPPOController(False, False, False, False, require_trained_encoders=True)
        obs_b = ic_base.observe(frame)
        assert obs_b["variant"] == "ppo"
        assert obs_b["state_dim"] == 7
        assert obs_b["intended_models"]["lstm_active"] is False
        assert obs_b["intended_models"]["gnn_active"] is False
        assert obs_b["intended_models"]["ppo_input_dim"] == 7

        # Ablation: PPO + LSTM -> 11-D
        ic_l = IntegratedLSTMGNNPPOController(True, False, False, False, require_trained_encoders=True)
        obs_l = ic_l.observe(frame)
        assert obs_l["variant"] == "lstm_ppo"
        assert obs_l["state_dim"] == 11
        assert obs_l["intended_models"]["lstm_active"] is True
        assert obs_l["intended_models"]["gnn_active"] is False

        # Ablation: PPO + GNN -> 11-D
        ic_g = IntegratedLSTMGNNPPOController(False, True, False, False, require_trained_encoders=True)
        obs_g = ic_g.observe(frame)
        assert obs_g["variant"] == "gnn_ppo"
        assert obs_g["state_dim"] == 11
        assert obs_g["intended_models"]["lstm_active"] is False
        assert obs_g["intended_models"]["gnn_active"] is True
    finally:
        ctrl.close()


def test_fastapi_runtime_ablation_switches_and_phase8_artifacts() -> None:
    try:
        with TestClient(app) as client:
            r1 = client.post("/api/config", json={"controller": "gnn_ppo", "useLstm": False, "useGnn": True})
            assert r1.status_code == 200
            ab1 = client.get("/api/controller/ablation").json()
            assert ab1["activeVariant"] == "gnn_ppo"
            assert ab1["stateDim"] == 11
            assert ab1["intendedModels"]["lstm"] is False
            assert ab1["intendedModels"]["gnn"] is True

            r2 = client.post("/api/config", json={"controller": "gnn_ppo", "useLstm": True, "useGnn": False})
            assert r2.status_code == 200
            ab2 = client.get("/api/controller/ablation").json()
            assert ab2["activeVariant"] == "lstm_ppo"
            assert ab2["stateDim"] == 11
            assert ab2["intendedModels"]["lstm"] is True
            assert ab2["intendedModels"]["gnn"] is False

            # Restore full proposed
            r3 = client.post("/api/config", json={"controller": "gnn_ppo", "useLstm": True, "useGnn": True})
            assert r3.status_code == 200
            ab3 = client.get("/api/controller/ablation").json()
            assert ab3["activeVariant"] == "full_ppo"
            assert ab3["stateDim"] == 18
    finally:
        service.controller.stop()

    p8 = json.loads((ROOT / "results" / "phase8_integrated_results.json").read_text(encoding="utf-8"))
    assert len(p8["ablation_switch_verification"]) == 5
    assert p8["closed_loop_trace_summary"]["decision_steps"] >= 30
    assert (ROOT / p8["closed_loop_trace_summary"]["trace_csv"]).is_file()
    for fig in p8["plot_files"].values():
        assert (ROOT / fig["png"]).is_file()
        assert (ROOT / fig["svg"]).is_file()
