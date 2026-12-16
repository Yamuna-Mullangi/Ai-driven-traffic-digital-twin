"""CPU-loadable forecasters and matched policy models for Kaggle training."""
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical

from models.gnn_encoder import MultiIntersectionGridGNN
from models.lstm_predictor import SUMOIntersectionLSTMForecaster
from models.rl_agents import PPOActorCritic, PPOTrainer

from .scenarios import digest


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


FORECAST_SHAPE = dict(input_dim=4, hidden_dim=32, num_layers=1, num_horizons=1, target_dim=1)


class LanePredictor:
    def __init__(self, path, lanes):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if list(lanes) != saved["lanes"] or saved["horizon_sec"] != 10:
            raise ValueError("Lane forecast checkpoint does not match the simulation topology or horizon")
        self.model = SUMOIntersectionLSTMForecaster(**FORECAST_SHAPE).eval()
        self.model.load_state_dict(saved["state_dict"], strict=True)
        self.center, self.scale = saved["center"], saved["scale"]
        self.eligible = np.asarray(saved["eligible"], dtype=bool)
        self.checkpoint = digest(path)

    @torch.inference_mode()
    def __call__(self, history):
        x = (torch.from_numpy(history) - self.center) / self.scale
        return self.model(x)[:, 0, 0].clamp_min(0).numpy()


class MatchedGridFeatures:
    """Both policy arms have exactly the same 22 inputs and rolling warm-up."""

    def __init__(self, reference):
        model_dir = Path(reference)
        graph_path = model_dir / "graph_encoder/marl_grid_gnn.pt"
        graph_ckpt = torch.load(graph_path, map_location="cpu", weights_only=True)["state_dict"]
        self.graph = MultiIntersectionGridGNN().eval()
        if tuple(graph_ckpt["norm_adj"].shape) != (6, 6):
            raise ValueError("Expected the verified six-junction GNN")
        self.graph.norm_adj = torch.empty((6, 6))
        self.graph.load_state_dict(graph_ckpt, strict=True)
        path = model_dir / "grid_forecast/grid_queue_lstm.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["history_steps"] != 6 or saved["horizons_sec"] != [5.0, 10.0, 15.0]:
            raise ValueError("Unexpected six-junction queue forecaster contract")
        self.axis_lstm = SUMOIntersectionLSTMForecaster(**saved["model_kwargs"]).eval()
        self.axis_lstm.load_state_dict(saved["state_dict"], strict=True)
        self.x_mean, self.x_scale = saved["x_mean"], saved["x_scale"]
        self.y_mean, self.y_scale = saved["y_mean"], saved["y_scale"]
        self.history = deque(maxlen=6)

    @torch.inference_mode()
    def __call__(self, sim, branch):
        frame = torch.from_numpy(sim.grid_features())
        self.history.append(frame)
        forecast = frame[:, None, :2].expand(-1, 3, -1)
        if branch == "gnn_lstm_ppo" and len(self.history) == 6:
            history = torch.stack(tuple(self.history), dim=1)
            yhat = self.axis_lstm((history - self.x_mean) / self.x_scale)
            forecast = (yhat * self.y_scale + self.y_mean).clamp_min(0)
        obs = frame.clone()
        obs[:, :2] = (obs[:, :2] / 20).clamp_max(1)
        if branch == "local_ppo":
            return obs
        messages, _ = self.graph(obs)
        states = torch.column_stack((obs, messages, ((forecast - self.y_mean) / self.y_scale).flatten(1)))
        if not torch.isfinite(states).all() or states.shape != (6, 22):
            raise ValueError("Non-finite or incompatible shared PPO features")
        return states


class GridActor:
    def __init__(self, model, branch, features, checkpoint=None):
        self.model, self.branch, self.features, self.checkpoint = model, branch, features, checkpoint

    @torch.inference_mode()
    def targets(self, sim, frame):
        actions = self.model.actor_net(self.features(sim, self.branch)).argmax(-1).tolist()
        return {key: (signal.phase + action) % 2
                for (key, signal), action in zip(sim.signals.items(), actions, strict=True)}


class DuelingDDQN(nn.Module):
    def __init__(self, n_phases):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(-2), nn.Linear(n_phases * 4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.value = nn.Linear(64, 1)
        self.advantage = nn.Linear(64, n_phases)

    def forward(self, phase_tensor):
        h = self.encoder(phase_tensor)
        advantage = self.advantage(h)
        return self.value(h) + advantage - advantage.mean(dim=-1, keepdim=True)


class PhaseCompetitionQ(nn.Module):
    """MPLight-style pressure baseline using phase pairs, adapted to variable SUMO plans."""

    def __init__(self, _n_phases):
        super().__init__()
        self.phase_encoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU())
        self.competition = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, phase_tensor):
        h = self.phase_encoder(phase_tensor)
        phases = h.shape[-2]
        left, right = torch.broadcast_tensors(h.unsqueeze(-2), h.unsqueeze(-3))
        scores = self.competition(torch.cat((left, right), dim=-1)).squeeze(-1)
        mask = torch.eye(phases, dtype=torch.bool, device=h.device)
        valid = phase_tensor[..., 3] > 0
        scores = scores.masked_fill(mask | ~valid.unsqueeze(-2), 0)
        return scores.sum(dim=-1) / (valid.sum(dim=-1, keepdim=True) - 1).clamp_min(1)


Q_MODELS = {"dueling_ddqn": DuelingDDQN, "mplight_style": PhaseCompetitionQ}


def q_state(sim, features):
    width = max(len(phases) for phases in sim.phases.values())
    state = np.zeros((len(sim.signals), width, 4), dtype=np.float32)
    valid = np.zeros((len(sim.signals), width), dtype=bool)
    for index, (key, signal) in enumerate(sim.signals.items()):
        for phase, movements in enumerate(sim.phases[key]):
            upstream = sum(features[m.incoming, 0] * m.turn_share for m in movements)
            downstream = sum(features[m.outgoing, 0] * m.turn_share for m in movements if m.outgoing is not None)
            state[index, phase] = [(upstream - downstream) / 20, upstream / 20, float(phase == signal.phase), 1.0]
            valid[index, phase] = (phase == signal.phase or (signal.stage == "green" and signal.age >= 8))
    return state, valid


class QActor:
    def __init__(self, model, checkpoint=None):
        self.model, self.checkpoint = model, checkpoint

    @torch.inference_mode()
    def targets(self, sim, frame):
        states, valid = q_state(sim, frame)
        targets = self.model(torch.from_numpy(states)).masked_fill(~torch.from_numpy(valid), -torch.inf).argmax(-1)
        return dict(zip(sim.signals, targets.tolist(), strict=True))

class MaskedPPOTrainer(PPOTrainer):
    """Apply rollout masks during each update and reset GAE at agent boundaries."""

    def update(self, trajectories):
        rows = [row for trajectory in trajectories for row in trajectory]
        if any(not trajectory[-1][5] for trajectory in trajectories):
            raise ValueError("Each junction trajectory must end before the next begins.")
        states, actions, old_log_probs, rewards, values, dones, allowed = zip(*rows)
        advantages = np.zeros(len(rows), dtype=np.float32)
        last_gae = 0.0
        for index in reversed(range(len(rows))):
            next_value = 0.0 if dones[index] else values[index + 1]
            continuation = 0.0 if dones[index] else 1.0
            delta = rewards[index] * 0.1 + self.gamma * next_value - values[index]
            last_gae = delta + self.gamma * self.gae_lambda * continuation * last_gae
            advantages[index] = last_gae
        returns = advantages + np.array(values, dtype=np.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        states_t = torch.from_numpy(np.asarray(states, dtype=np.float32))
        actions_t = torch.tensor(actions, dtype=torch.long)
        old_lp = torch.tensor(old_log_probs, dtype=torch.float32)
        ret = torch.from_numpy(returns)
        adv = torch.from_numpy(advantages)
        legal = torch.tensor(allowed, dtype=torch.bool)
        losses = []
        indices = np.arange(len(rows))

        for _ in range(self.ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, len(rows), self.batch_size):
                batch = indices[start:start + self.batch_size]
                with_choice = legal[batch]
                logits, values_pred = self.policy(states_t[batch])
                logits = logits.clone()
                logits[~with_choice, 1] = -1e9
                distribution = Categorical(logits=logits)
                log_prob = distribution.log_prob(actions_t[batch])
                entropy = logits.new_zeros(())
                policy_loss = logits.new_zeros(())
                if with_choice.any():
                    ratio = (log_prob[with_choice] - old_lp[batch][with_choice]).exp()
                    batch_adv = adv[batch][with_choice]
                    clipped = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
                    policy_loss = -torch.minimum(ratio * batch_adv, clipped * batch_adv).mean()
                    entropy = distribution.entropy()[with_choice].mean()
                value_loss = F.smooth_l1_loss(values_pred, ret[batch])
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5, error_if_nonfinite=True)
                self.optimizer.step()
                losses.append((policy_loss.item(), value_loss.item(), entropy.item()))

        return dict(zip(("policy_loss", "value_loss", "entropy"), [float(x) for x in np.mean(losses, axis=0)]))

def make_trainer(policy):
    return MaskedPPOTrainer(policy, lr=3e-4, gamma=0.96, gae_lambda=0.95, clip_eps=0.2)

