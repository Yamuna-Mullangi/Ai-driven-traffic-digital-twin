"""Stage 4 verification tests for trained SUMO GNN encoder & PyTorch XAI explainer."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from models.gnn_encoder import load_trained_sumo_gnn
from models.rl_agents import DQNetwork, PPOActorCritic
from models.xai_explainer import build_explainable_decision, compute_policy_attributions


def test_trained_sumo_gnn_checkpoint_and_inference() -> None:
    model, meta = load_trained_sumo_gnn(
        "models/checkpoints/sumo_gnn_encoder.pt", require_trained=True
    )
    assert meta["trained"] is True
    assert meta["trained_test_rmse"] < meta["untrained_test_rmse"]

    import torch

    x = torch.rand(5, 5, dtype=torch.float32)
    emb, spatial_vec, next_q = model(x)
    assert emb.shape == (5, 8)
    assert spatial_vec.shape == (4,)
    assert next_q.shape == (4,)


def test_xai_policy_attributions_and_decision() -> None:
    feat_names = [f"f_{i}" for i in range(18)]
    state = np.linspace(0.1, 0.9, 18, dtype=np.float32)

    ppo = PPOActorCritic(state_dim=18, action_dim=2)
    attr_ppo = compute_policy_attributions(ppo, state, feat_names, is_dqn=False)
    assert len(attr_ppo) == 18
    assert abs(sum(a["attribution"] for a in attr_ppo) - 1.0) < 1e-2

    dqn = DQNetwork(state_dim=18, action_dim=2)
    attr_dqn = compute_policy_attributions(dqn, state, feat_names, is_dqn=True)
    assert len(attr_dqn) == 18

    dummy_frame = {
        "approaches": {
            "N": {"queue": 3},
            "S": {"queue": 2},
            "E": {"queue": 5},
            "W": {"queue": 4},
        },
        "gnnSpatialVector": [0.12, -0.34, 0.05, 0.21],
        "emergency": {"active": False, "approach": None},
        "signal": {"phaseTimer": 12.0},
        "weather": "rain",
    }
    dec = build_explainable_decision(
        decision_seq=1,
        sim_time=15.0,
        controller="full_ppo",
        action_label="SWITCH_PHASE",
        previous_phase="NS_GREEN",
        next_phase="NS_YELLOW",
        frame=dummy_frame,
        lstm_pred_ns=5.4,
        lstm_pred_ew=8.9,
        reward_delta=0.45,
        attributions=attr_ppo,
    )
    assert dec["factors"]["northQueue"] == 3
    assert dec["factors"]["weatherCondition"] == "rain"
    assert len(dec["xaiAttributions"]) == 18
