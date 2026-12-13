"""Phase 7 verification tests for RL Environment, Safety Masking, PPO, DQN & Latency."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from backend.rl_environment import AGENT_SPECS, SUMOTrafficRLEnv, compute_flow_reward
from models.rl_agents import DQNetwork, PPOActorCritic, ReplayDQNAgent


def test_rl_observation_action_reward_and_safety_transitions() -> None:
    # 1. Reward component monotonicity checks
    r_base = compute_flow_reward(10.0, 10.0, total_queue=4.0, throughput_delta=1, ev_wait_sec=0.0, co2_rate_gps=20.0, did_switch=False, mean_wait=2.0)
    r_more_tp = compute_flow_reward(10.0, 10.0, total_queue=4.0, throughput_delta=3, ev_wait_sec=0.0, co2_rate_gps=20.0, did_switch=False, mean_wait=2.0)
    r_switched = compute_flow_reward(10.0, 10.0, total_queue=4.0, throughput_delta=1, ev_wait_sec=0.0, co2_rate_gps=20.0, did_switch=True, mean_wait=2.0)
    r_ev_delay = compute_flow_reward(10.0, 10.0, total_queue=4.0, throughput_delta=1, ev_wait_sec=2.0, co2_rate_gps=20.0, did_switch=False, mean_wait=2.0)
    assert r_more_tp > r_base
    assert r_switched < r_base
    assert r_ev_delay < r_base

    # 2. Policy masking guarantees SWITCH=1 is impossible when allow_switch=False
    ppo = PPOActorCritic(state_dim=18, action_dim=2)
    s_t = torch.randn(18)
    for _ in range(15):
        a, _, _ = ppo.select_action(s_t, deterministic=False, allow_switch=False)
        assert a == 0
    dqn = ReplayDQNAgent(state_dim=7, action_dim=2)
    for _ in range(15):
        assert dqn.select_action(np.zeros(7, dtype=np.float32), epsilon=1.0, allow_switch=False) == 0

    # 3. Real SUMO env reset, step, action blocking during min_green & safe yellow/all-red clearance
    env = SUMOTrafficRLEnv(agent_type="full_ppo", decision_interval_sec=5.0, seed=42, require_trained_encoders=True)
    try:
        s0, info0 = env.reset(seed=42, weather="clear")
        assert s0.shape == (18,)
        assert info0["frame"]["engineSource"] == "external_sumo_traci"
        assert info0["frame"]["signal"]["canSwitch"] is False

        # Early switch before min_green=8s must be blocked cleanly
        s1, _, i1 = env.step(1)
        assert s1.shape == (18,)
        assert env.ctrl.blocked_early_switches == 1
        assert i1["frame"]["signal"]["phase"] == "NS_GREEN"

        # Step past min_green, then execute valid switch -> YELLOW (3s) + ALL_RED (1s) -> EW_GREEN
        env.step(0)
        _, _, i3 = env.step(1)
        assert env.ctrl.executed_switches >= 1
        assert env.ctrl.yellow_transitions >= 1
        assert env.ctrl.all_red_transitions >= 1
        assert i3["frame"]["signal"]["phase"] == "EW_GREEN"
    finally:
        env.close()


def test_phase7_checkpoints_histories_and_unseen_eval() -> None:
    for agent_name, spec in AGENT_SPECS.items():
        ckpt = ROOT / "models" / "checkpoints" / f"sumo_{agent_name}_agent.pt"
        assert ckpt.is_file()
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert int(payload["state_dim"]) == spec.state_dim
        assert "config" in payload

        hist = json.loads((ROOT / "results" / f"sumo_{agent_name}_training_history.json").read_text(encoding="utf-8"))
        assert len(hist) == 36
        for row in hist:
            assert {"total_reward", "avg_wait_sec", "avg_queue", "throughput"}.issubset(row.keys())

    p7 = json.loads((ROOT / "results" / "phase7_rl_experiments.json").read_text(encoding="utf-8"))
    assert p7["action_validity_and_latency"]["ppo_masked_actions_all_zero"] is True
    assert p7["action_validity_and_latency"]["dqn_masked_actions_all_zero"] is True
    assert p7["action_validity_and_latency"]["live_sumo_early_switch_blocked_count"] >= 1
    assert p7["action_validity_and_latency"]["live_sumo_yellow_transitions"] >= 1
    assert p7["action_validity_and_latency"]["live_sumo_all_red_transitions"] >= 1
    for name in ("dqn", "ppo", "full_ppo"):
        assert p7["action_validity_and_latency"]["inference_latency_ms"][name]["mean_ms"] < 5.0

    for sc_key in ("unseen_rain", "unseen_peak_emergency"):
        for strat in ("fixed_time", "actuated", "dqn", "ppo", "full_ppo"):
            assert strat in p7["unseen_seeds_evaluation"][sc_key]

    for fig in p7["plot_files"].values():
        assert (ROOT / fig["png"]).is_file()
        assert (ROOT / fig["svg"]).is_file()
