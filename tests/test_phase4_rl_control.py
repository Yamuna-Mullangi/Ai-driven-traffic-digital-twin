"""Phase 4 RL Verification Tests: Gymnasium Env, Safety Transitions, Max-Pressure & Checkpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium import spaces

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rl_environment import (
    GYM_BASE_FEATURE_NAMES,
    GymSUMOSignalEnv,
    Phase4RLInferenceController,
    RewardWeights,
    build_gym_observation,
    compute_normalized_rl_reward,
)

CKPT_DIR = ROOT / "models" / "checkpoints"
RESULTS_DIR = ROOT / "results"


def test_gym_env_api_observation_and_safety_constraints() -> None:
    # 1. Core 11-D and extension 22-D Gymnasium spaces
    env = GymSUMOSignalEnv(episode_sec=21.0, decision_interval_sec=3.0, seed=42, include_extensions=False)
    env_ext = GymSUMOSignalEnv(episode_sec=12.0, decision_interval_sec=3.0, seed=42, include_extensions=True)
    assert isinstance(env.observation_space, spaces.Box)
    assert env.observation_space.shape == (11,)
    assert len(GYM_BASE_FEATURE_NAMES) == 11
    assert env_ext.observation_space.shape == (22,)
    assert isinstance(env.action_space, spaces.Discrete) and env.action_space.n == 2

    try:
        obs, info = env.reset(seed=42)
        assert obs.shape == (11,) and env.observation_space.contains(obs)
        assert info["allow_switch"] is False

        # Early switch before min_green=8s must be blocked safely (no conflicting green)
        obs1, rew1, term1, trunc1, info1 = env.step(1)
        assert obs1.shape == (11,) and env.observation_space.contains(obs1)
        assert np.isfinite(rew1) and term1 is False and trunc1 is False
        assert env.ctrl.blocked_early_switches >= 1
        assert info1["frame"]["signal"]["phase"] == "NS_GREEN"

        # Step past min_green then execute valid switch -> YELLOW + ALL_RED -> EW_GREEN
        for _ in range(3):
            obs, _, _, _, info = env.step(0)
        assert info["allow_switch"] is True
        _, _, _, _, info_sw = env.step(1)
        assert env.ctrl.yellow_transitions >= 1
        assert env.ctrl.all_red_transitions >= 1
        assert info_sw["frame"]["signal"]["phase"] in {"YELLOW_TO_EW", "ALL_RED_TO_EW", "EW_GREEN"}
        assert not (info_sw["frame"]["signal"]["nsColor"] == "green" and info_sw["frame"]["signal"]["ewColor"] == "green")
        _, _, _, _, info_after = env.step(0)
        assert info_after["frame"]["signal"]["phase"] == "EW_GREEN"

        # Run until truncated=True and verify episode statistics
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(0)
            done = term or trunc
        stats = info["episode_statistics"]
        assert {"episode_reward", "avg_wait_sec", "avg_queue_veh", "avg_delay_sec", "avg_travel_time_sec", "throughput_veh"}.issubset(stats.keys())
    finally:
        env.close()
        env_ext.close()


def test_reward_weights_monotonicity() -> None:
    r0 = compute_normalized_rl_reward(10.0, 10.0, 4.0, 2.0, 1, False, weights=RewardWeights("balanced"))
    r_q_heavy = compute_normalized_rl_reward(10.0, 10.0, 4.0, 2.0, 1, False, weights=RewardWeights("qh", w_queue=0.9))
    r_tp = compute_normalized_rl_reward(10.0, 10.0, 4.0, 2.0, 4, False, weights=RewardWeights("balanced"))
    assert r_q_heavy < r0
    assert r_tp > r0


def test_phase4_saved_checkpoints_and_5_baseline_results() -> None:
    for fname, algo in [("phase4_ppo_agent.pt", "ppo"), ("phase4_dqn_agent.pt", "dqn")]:
        ckpt = CKPT_DIR / fname
        assert ckpt.is_file(), f"Missing {fname}"
        ctrl = Phase4RLInferenceController(str(ckpt))
        assert ctrl.algo == algo
        assert ctrl.state_dim == 11
        sample = np.zeros(11, dtype=np.float32)
        assert ctrl.select_action(sample, allow_switch=False) == 0
        assert ctrl.select_action(sample, allow_switch=True) in (0, 1)

    res = json.loads((RESULTS_DIR / "phase4_rl_results.json").read_text(encoding="utf-8"))
    assert [b["strategy"] for b in res["baseline_comparison"]] == [
        "fixed_time",
        "actuated",
        "max_pressure",
        "dqn",
        "ppo",
    ]
    assert set(res["reward_sensitivity"].keys()) == {"balanced", "queue_heavy", "throughput_heavy"}
    for stem in ("phase4_rl_training_curves", "phase4_baseline_comparison"):
        assert (ROOT / "plots" / f"{stem}.png").is_file()
        assert (ROOT / "plots" / f"{stem}.svg").is_file()
