"""Explainable AI (XAI) module for NexusTwin ITS PyTorch RL signal controllers.

Computes genuine gradient-based feature attributions (saliency = |d(DeltaLogit)/dx_i * x_i|)
directly from the active PyTorch PPOActorCritic or DQNetwork, paired with domain-grounded
causal factor explanations for every live signal decision.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def compute_policy_attributions(
    net: Optional[nn.Module],
    state_vec: np.ndarray,
    feature_names: List[str],
    is_dqn: bool = False,
) -> List[Dict[str, Any]]:
    """Computes normalized gradient*input feature importance scores from the PyTorch policy/Q-net."""
    if net is None or len(state_vec) == 0 or len(feature_names) != len(state_vec):
        return []

    x = torch.tensor(state_vec, dtype=torch.float32, requires_grad=True)
    out = net(x.unsqueeze(0))
    logits = out[0] if isinstance(out, tuple) else out
    logits = logits.squeeze(0)
    # Margin favoring SWITCH_PHASE (1) vs KEEP_PHASE (0)
    margin = logits[1] - logits[0] if logits.numel() >= 2 else logits[0]
    net.zero_grad()
    margin.backward()

    grad = x.grad.detach().numpy() if x.grad is not None else np.zeros_like(state_vec)
    raw_scores = np.abs(grad * np.where(np.abs(state_vec) > 1e-4, state_vec, 1.0))
    total = float(raw_scores.sum()) + 1e-8
    norm_scores = raw_scores / total

    ranked = sorted(
        [
            {
                "feature": name,
                "value": round(float(val), 4),
                "attribution": round(float(score), 4),
                "signedSensitivity": round(float(g), 4),
            }
            for name, val, score, g in zip(feature_names, state_vec, norm_scores, grad)
        ],
        key=lambda item: item["attribution"],
        reverse=True,
    )
    return ranked


def build_explainable_decision(
    decision_seq: int,
    sim_time: float,
    controller: str,
    action_label: str,
    previous_phase: str,
    next_phase: str,
    frame: Dict[str, Any],
    lstm_pred_ns: float,
    lstm_pred_ew: float,
    reward_delta: float,
    attributions: Optional[List[Dict[str, Any]]] = None,
    ev_override: bool = False,
) -> Dict[str, Any]:
    """Constructs a frontend-compatible ExplainableDecision with PyTorch XAI attributions."""
    app = frame["approaches"]
    nq = float(app["N"]["queue"])
    sq = float(app["S"]["queue"])
    eq = float(app["E"]["queue"])
    wq = float(app["W"]["queue"])
    spatial = frame.get("gnnSpatialVector", [0.0, 0.0, 0.0, 0.0])
    gnn_ns = round(float(spatial[0]), 3) if len(spatial) > 0 else 0.0
    gnn_ew = round(float(spatial[1]), 3) if len(spatial) > 1 else 0.0
    ev_active = bool(frame["emergency"]["active"])
    phase_elapsed = float(frame["signal"]["phaseTimer"])
    weather = str(frame["weather"])

    if ev_override:
        ev_app = frame["emergency"]["approach"] or "E"
        reason = (
            f"Emergency preemption active for {ev_app} corridor: safe clearance transition "
            f"from {previous_phase} toward {next_phase} while enforcing yellow/all-red interlock."
        )
    elif controller == "fixed_time":
        reason = f"Fixed-time cycle threshold reached ({phase_elapsed:.1f}s); advancing {previous_phase} -> {next_phase}."
    elif controller == "actuated":
        reason = (
            f"Actuated queue check: NS={nq + sq:.0f}, EW={eq + wq:.0f}; "
            f"selected {action_label} after {phase_elapsed:.1f}s."
        )
    else:
        top_feats = ", ".join(f"{a['feature']} ({a['attribution']*100:.0f}%)" for a in (attributions or [])[:3])
        reason = (
            f"{controller.upper()} selected {action_label} ({previous_phase} -> {next_phase}) | "
            f"NS_q={nq+sq:.0f}, EW_q={eq+wq:.0f}, LSTM=[{lstm_pred_ns:.1f}, {lstm_pred_ew:.1f}], "
            f"GNN=[{gnn_ns:+.2f}, {gnn_ew:+.2f}]"
            + (f" | Top XAI: {top_feats}" if top_feats else "")
        )

    # Map ALL_RED_* phases cleanly to UI SignalPhaseId
    def _ui_phase(p: str) -> str:
        if "NS_GREEN" in p:
            return "NS_GREEN"
        if "NS_YELLOW" in p or "TO_EW" in p:
            return "NS_YELLOW"
        if "EW_GREEN" in p:
            return "EW_GREEN"
        return "EW_YELLOW"

    return {
        "id": f"dec-{decision_seq}-{int(round(sim_time * 10))}",
        "simTime": round(sim_time, 1),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "controller": controller if controller in ("fixed_time", "actuated", "dqn", "ppo", "gnn_ppo") else "gnn_ppo",
        "controllerVariant": controller,
        "action": action_label,
        "previousPhase": _ui_phase(previous_phase),
        "nextPhase": _ui_phase(next_phase),
        "reason": reason,
        "factors": {
            "northQueue": int(nq),
            "southQueue": int(sq),
            "eastQueue": int(eq),
            "westQueue": int(wq),
            "predictedNsDemand": round(float(lstm_pred_ns), 2),
            "predictedEwDemand": round(float(lstm_pred_ew), 2),
            "gnnSpatialPressureNs": gnn_ns,
            "gnnSpatialPressureEw": gnn_ew,
            "weatherCondition": weather,
            "emergencyActive": ev_active,
            "phaseElapsedSec": round(phase_elapsed, 1),
            "rewardDelta": round(float(reward_delta), 3),
        },
        "xaiAttributions": attributions or [],
    }
