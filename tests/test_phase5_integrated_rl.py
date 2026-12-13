"""Phase 5 Verification Tests: Causal LSTM+GNN+PPO Fusion, Graph Mapping & Checkpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rl_environment import (
    PHASE5_ABLATION_DIMS,
    PHASE5_LSTM_FEATURE_NAMES,
    GymSUMOSignalEnv,
    OnlineSUMOLSTM,
    Phase5RLInferenceController,
)
from models.gnn_encoder import SUMO_NODE_ORDER, build_sumo_edge_index, build_sumo_normalized_adjacency

CKPT_DIR = ROOT / "models" / "checkpoints"
RESULTS_DIR = ROOT / "results"


def test_phase5_fused_dimensions_timestamps_and_no_leakage() -> None:
    # 1. Verify SUMO intersection graph is distinct 5-node topology (not PEMS-BAY 325-node graph)
    assert SUMO_NODE_ORDER == ["J0", "N_in", "S_in", "E_in", "W_in"]
    assert tuple(build_sumo_normalized_adjacency().shape) == (5, 5)
    assert int(build_sumo_edge_index().max().item()) == 4
    assert len(PHASE5_LSTM_FEATURE_NAMES) == 6

    # 2. Verify zero future leakage and monotonic prediction timestamps on causal LSTM wrapper
    lstm = OnlineSUMOLSTM(require_trained=True)
    lstm.reset()
    base_frame = {
        "simTime": 3.0,
        "approaches": {
            "N": {"count": 4, "queue": 2, "avg_speed": 10.0, "avg_wait": 1.0, "occupancyPct": 12.0},
            "S": {"count": 3, "queue": 1, "avg_speed": 11.0, "avg_wait": 0.5, "occupancyPct": 10.0},
            "E": {"count": 5, "queue": 3, "avg_speed": 8.0, "avg_wait": 2.0, "occupancyPct": 15.0},
            "W": {"count": 4, "queue": 2, "avg_speed": 9.0, "avg_wait": 1.5, "occupancyPct": 13.0},
        },
        "signal": {"nsColor": "green", "phaseTimer": 6.0},
        "summary": {"avgSpeedKmh": 34.2},
        "weatherCode": 0.0,
    }
    out_t3 = lstm.update_and_predict_causal(base_frame, push_sample=True)
    assert out_t3["prediction_timestamp_sec"] == 3.0
    assert out_t3["target_timestamps_sec"] == [8.0, 18.0, 33.0]
    assert len(out_t3["vec6"]) == 6
    assert out_t3["buffer_len"] == 1

    # Snapshot prediction at t=3.0 must be unaffected by different future states after reset
    lstm_future = OnlineSUMOLSTM(require_trained=True)
    lstm_future.reset()
    out_t3_repeat = lstm_future.update_and_predict_causal(base_frame, push_sample=True)
    assert out_t3_repeat["vec6"] == out_t3["vec6"]
    # Backwards non-causal simTime jump must raise RuntimeError
    with pytest.raises(RuntimeError):
        lstm_future.update_and_predict_causal({**base_frame, "simTime": 1.0}, push_sample=True)

    # 3. Verify all 4 fused state dimensions in GymSUMOSignalEnv with SUMO+TraCI
    for mode, exp_dim in PHASE5_ABLATION_DIMS.items():
        env = GymSUMOSignalEnv(
            episode_sec=12.0,
            decision_interval_sec=3.0,
            seed=42,
            ablation_mode=mode,
            require_trained_encoders=True,
        )
        try:
            obs, info = env.reset(seed=42)
            assert obs.shape == (exp_dim,)
            assert env.observation_space.contains(obs)
            meta = info["fusion_metadata"]
            assert meta["ablation_mode"] == mode
            assert meta["gnn_node_order"] == SUMO_NODE_ORDER
            if "lstm" in mode:
                assert meta["lstm_trained"] is True
                assert meta["prediction_timestamp_sec"] == float(info["frame"]["simTime"])
            if "gnn" in mode:
                assert meta["gnn_checkpoint_verified"] is True

            obs_next, rew, term, trunc, step_info = env.step(0)
            assert obs_next.shape == (exp_dim,) and env.observation_space.contains(obs_next)
            assert np.isfinite(rew) and term is False and trunc is False
        finally:
            env.close()


def test_phase5_saved_checkpoints_and_ablation_report() -> None:
    expected = {
        "ppo_only": 11,
        "lstm_ppo": 17,
        "gnn_ppo": 15,
        "lstm_gnn_ppo": 21,
    }
    for mode, dim in expected.items():
        ckpt = CKPT_DIR / f"phase5_{mode}.pt"
        assert ckpt.is_file(), f"Missing Phase 5 checkpoint {ckpt}"
        ctrl = Phase5RLInferenceController(str(ckpt))
        assert ctrl.algo == "ppo"
        assert ctrl.state_dim == dim
        vec = np.zeros(dim, dtype=np.float32)
        assert ctrl.select_action(vec, allow_switch=False) == 0
        assert ctrl.select_action(vec, allow_switch=True) in (0, 1)

    res_path = RESULTS_DIR / "phase5_integrated_rl_results.json"
    assert res_path.is_file(), "Missing results/phase5_integrated_rl_results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    for rname in ("stationary_peak", "dynamic_surge_rain"):
        variants = data["regimes"][rname]["variants"]
        assert [v["mode"] for v in variants] == ["ppo_only", "lstm_ppo", "gnn_ppo", "lstm_gnn_ppo"]
