"""Stage 5 pre-flight test for SUMOTrafficRLEnv across all 6 RL agent specs."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rl_environment import AGENT_SPECS, SUMOTrafficRLEnv


def test_rl_env_state_dims_and_step() -> None:
    for agent_name, spec in AGENT_SPECS.items():
        env = SUMOTrafficRLEnv(
            agent_type=agent_name,
            decision_interval_sec=5.0,
            seed=42,
            weather="clear",
            require_trained_encoders=True,
        )
        try:
            s0, info0 = env.reset()
            assert s0.shape == (spec.state_dim,), f"{agent_name} expected {spec.state_dim}, got {s0.shape}"
            assert info0["frame"]["engineSource"] == "external_sumo_traci"
            s1, reward, info1 = env.step(0)
            assert s1.shape == (spec.state_dim,)
            assert isinstance(reward, float)
            assert info1["frame"]["simTime"] >= 5.0
        finally:
            env.close()
