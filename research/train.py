"""Kaggle-only fitting, with atomic checkpoints keyed to the study protocol."""
from copy import deepcopy
from collections import deque
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from models.lstm_predictor import SUMOIntersectionLSTMForecaster
from models.rl_agents import PPOActorCritic

from .controllers import LiveController
from .learning import FORECAST_SHAPE, MatchedGridFeatures, Q_MODELS, make_trainer, q_state, save_checkpoint
from .scenarios import CALIBRATION_SEEDS, DECISION, STRESS
from .simulation import Simulation


def _lane_rollout(client, network, seed, scenario, mode):
    with TemporaryDirectory() as temporary:
        with Simulation(client, network, seed, scenario, temporary) as sim:
            controller = LiveController(sim, mode)
            reads = []
            for _ in range(network.duration // DECISION):
                features = sim.features()
                reads.append(features)
                targets, *_ = controller.decide(features)
                sim.step(targets)
            reads.append(sim.features())
            return sim.lanes, np.asarray(reads)


def fit_forecast(client, network, output, protocol, pilot=False):
    if output.exists():
        if torch.load(output, map_location="cpu", weights_only=True)["protocol"] != protocol:
            raise ValueError(f"Forecast protocol changed: {output}")
        return

    def batch(seeds):
        windows, targets = [], []
        lanes = None
        for index, seed in enumerate(seeds):
            names, series = _lane_rollout(client, network, seed, STRESS[index % 4],
                                         ("fixed_time", "max_pressure")[index // 4 % 2])
            if lanes is not None and lanes != names:
                raise ValueError("Lane order changed across forecast episodes")
            lanes = names
            for step in range(5, len(series) - 2):
                windows.append(series[step - 5:step + 1].transpose(1, 0, 2))
                targets.append(series[step + 2, :, 0])
        return lanes, np.stack(windows), np.stack(targets)

    lanes, x, y = batch(range(8101, 8105 if pilot else 8117))
    validation_lanes, vx, vy = batch(CALIBRATION_SEEDS)
    if lanes != validation_lanes:
        raise ValueError("Forecast calibration lane order differs")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    center = torch.from_numpy(x.mean(axis=(0, 1, 2)))
    scale = torch.from_numpy(x.std(axis=(0, 1, 2)).clip(1e-3))
    train_x = ((torch.from_numpy(x.reshape(-1, 6, 4)) - center) / scale).to(device)
    train_y = torch.from_numpy(y.reshape(-1)).to(device)
    val_x = ((torch.from_numpy(vx.reshape(-1, 6, 4)) - center) / scale).to(device)
    model = SUMOIntersectionLSTMForecaster(**FORECAST_SHAPE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.SmoothL1Loss()
    best = None
    start_epoch = 1
    resume = output.with_suffix(".resume.pt")
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["protocol"] != protocol:
            raise ValueError("Forecast resume protocol differs")
        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        best = state["best_mae"], state["best_epoch"], state["best_state"], state["prediction"].numpy()
        start_epoch = state["epoch"] + 1
    epochs = 2 if pilot else 16
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), device=device)
        for indices in order.split(512):
            prediction = model(train_x[indices])[:, 0, 0]
            loss = loss_fn(prediction, train_y[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            validation = torch.cat([model(data)[:, 0, 0].clamp_min(0) for data in val_x.split(1024)])
        prediction = validation.cpu().numpy().reshape(vy.shape)
        mae = float(np.abs(prediction - vy).mean())
        if best is None or mae < best[0]:
            best = (mae, epoch, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}, prediction)
        save_checkpoint(resume, {
            "protocol": protocol, "epoch": epoch, "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            "best_mae": best[0], "best_epoch": best[1], "best_state": best[2], "prediction": torch.from_numpy(best[3]),
        })
        print(f"{network.name} lane LSTM epoch {epoch}/{epochs}, calibration MAE {mae:.3f}", flush=True)
    forecast_mae = np.abs(vy - best[3]).mean(axis=0)
    persist_mae = np.abs(vy - vx[:, :, -1, 0]).mean(axis=0)
    save_checkpoint(output, {
        "state_dict": best[2], "epoch": best[1], "center": center, "scale": scale, "protocol": protocol,
        "lanes": list(lanes), "horizon_sec": 10, "eligible": (forecast_mae < persist_mae).tolist(),
        "calibration_forecast_mae": best[0], "calibration_persistence_mae": float(persist_mae.mean()),
        "calibration_seeds": list(CALIBRATION_SEEDS),
    })


def _torch_and_rng(seed, resume_path, protocol, model, optimizer):
    rng = np.random.default_rng(seed)
    if not resume_path.exists():
        return rng, [], None
    resumed = torch.load(resume_path, map_location="cpu", weights_only=True)
    if resumed["protocol"] != protocol:
        raise ValueError(f"Cannot resume a different study protocol from {resume_path}")
    model.load_state_dict(resumed["state_dict"], strict=True)
    optimizer.load_state_dict(resumed["optimizer"])
    torch.set_rng_state(resumed["torch_rng"])
    algorithm, keys, index, has_gauss, cached = resumed["numpy_global"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), index, has_gauss, cached))
    rng.bit_generator.state = resumed["rng"]
    return rng, resumed["history"], resumed.get("extra")


def _progress(path, model, optimizer, rng, history, protocol, extra=None):
    global_rng = list(np.random.get_state())
    global_rng[1] = global_rng[1].tolist()
    save_checkpoint(path, {
        "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "extra": extra,
        "torch_rng": torch.get_rng_state(), "rng": rng.bit_generator.state, "numpy_global": global_rng,
        "history": history, "protocol": protocol,
    })


def _rewards(sim, old_wait, switched):
    local, next_wait = {}, {}
    for key, edges in sim.train_topology["inbound_edges"].items():
        next_wait[key] = sum(sim.api.edge.getWaitingTime(edge) for edge in edges.values())
        queue = sum(sim.api.edge.getLastStepHaltingNumber(edge) for edge in edges.values())
        local[key] = -0.04 * (next_wait[key] - old_wait[key]) - 0.16 * queue - 0.35 * switched[key]
    rewards = {
        key: local[key] + 0.35 * float(np.mean([local[neighbor] for neighbor in neighbors]))
        for key, neighbors in sim.train_topology["neighbors"].items()
    }
    return next_wait, rewards


def _ppo_episode(sim, model, grid, branch):
    trajectories = {key: [] for key in sim.signals}
    old_wait = dict.fromkeys(sim.signals, 0.0)
    steps = sim.network.duration // DECISION
    for index in range(steps):
        states = grid(sim, branch)
        decisions, targets = {}, {}
        for row, (key, signal) in enumerate(sim.signals.items()):
            legal = signal.stage == "green" and signal.age >= 8
            action, log_prob, value = model.select_action(states[row], allow_switch=legal)
            decisions[key] = (action, log_prob, value, legal)
            targets[key] = (signal.phase + action) % 2
        executed = sim.step(targets)
        old_wait, rewards = _rewards(sim, old_wait, executed)
        for row, key in enumerate(sim.signals):
            action, log_prob, value, legal = decisions[key]
            trajectories[key].append((states[row].numpy(), action, log_prob, rewards[key], value, index + 1 == steps, legal))
    return list(trajectories.values())


def fit_ppo(client, network, output, reference, branch, seed, episodes, protocol):
    torch.manual_seed(seed)
    np.random.seed(seed)
    width = 8 if branch == "local_ppo" else 22
    model = PPOActorCritic(width, 2, 64)
    if width == 22:
        # Both 22-input arms start from the same 16-input parent with zero forecast weights.
        torch.manual_seed(seed)
        parent = PPOActorCritic(16, 2, 64)
        state = parent.state_dict()
        for key in ("actor_net.0.weight", "critic_net.0.weight"):
            state[key] = nn.functional.pad(state[key], (0, 6))
        model.load_state_dict(state, strict=True)
    trainer = make_trainer(model)
    resume = output.with_suffix(".resume.pt")
    rng, history, _ = _torch_and_rng(seed, resume, protocol, model, trainer.optimizer)
    features = MatchedGridFeatures(reference)
    for index in range(len(history), episodes):
        features.history.clear()
        with TemporaryDirectory() as temporary:
            with Simulation(client, network, 8601 + index, STRESS[index % 4], temporary) as sim:
                trajectories = _ppo_episode(sim, model, features, branch)
            metrics = trainer.update(trajectories)
        history.append({"episode": index + 1,
                        "mean_reward": float(np.mean([r[3] for rows in trajectories for r in rows])), **metrics})
        _progress(resume, model, trainer.optimizer, rng, history, protocol)
    save_checkpoint(output, {"state_dict": model.state_dict(), "history": history, "state_width": width,
                             "episodes": episodes, "protocol": protocol})
    print(f"{branch} seed {seed}: {episodes} matched PPO episodes saved", flush=True)


def _q_update(model, target, optimizer, replay, rng):
    batch = [replay[i] for i in rng.choice(len(replay), 64, replace=False)]
    x, actions, rewards, y, valid, done = [torch.from_numpy(np.asarray(values)) for values in zip(*batch)]
    x, y = x.float(), y.float()
    q = model(x).gather(1, actions[:, None]).squeeze(1)
    with torch.no_grad():
        best = model(y).masked_fill(~valid, -torch.inf).argmax(1)
        future = target(y).gather(1, best[:, None]).squeeze(1)
    loss = nn.functional.smooth_l1_loss(q, rewards.float() + 0.96 * future * (~done))
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach())


def _q_episode(sim, model, target, optimizer, replay, rng, epsilon):
    losses, rewards = [], []
    steps = sim.network.duration // DECISION
    frame = sim.features()
    for index in range(steps):
        states, valid = q_state(sim, frame)
        with torch.inference_mode():
            greedy = model(torch.from_numpy(states)).masked_fill(~torch.from_numpy(valid), -torch.inf).argmax(1).tolist()
        actions = np.asarray([rng.choice(np.flatnonzero(allowed)) if rng.random() < epsilon else choice
                              for choice, allowed in zip(greedy, valid, strict=True)])
        sim.step(dict(zip(sim.signals, actions.tolist(), strict=True)))
        frame = sim.features()
        future, future_valid = q_state(sim, frame)
        for row, key in enumerate(sim.signals):
            reward = -float(frame[sim.lanes_at_signal[key], 0].sum()) / 20
            replay.append((states[row].tolist(), int(actions[row]), reward, future[row].tolist(),
                           future_valid[row].tolist(), index == steps - 1))
            rewards.append(reward)
        if len(replay) >= 64 and index % 4 == 0:
            losses.append(_q_update(model, target, optimizer, replay, rng))
        if index % 80 == 0:
            target.load_state_dict(model.state_dict())
    return {"mean_reward": float(np.mean(rewards)), "value_loss": float(np.mean(losses)) if losses else None}


def fit_q(client, network, output, branch, seed, episodes, protocol):
    torch.manual_seed(seed)
    np.random.seed(seed)
    with TemporaryDirectory() as temporary:
        with Simulation(client, network, 8601, "normal", temporary) as sim:
            width = max(len(phases) for phases in sim.phases.values())
    model = Q_MODELS[branch](width)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    resume = output.with_suffix(".resume.pt")
    rng, history, state = _torch_and_rng(seed, resume, protocol, model, optimizer)
    target = deepcopy(model).eval()
    replay = deque(maxlen=8000)
    if state is not None:
        target.load_state_dict(state["target"])
        replay.extend(state["replay"])
    for index in range(len(history), episodes):
        with TemporaryDirectory() as temporary:
            with Simulation(client, network, 8601 + index, STRESS[index % 4], temporary) as sim:
                epsilon = max(0.1, 1 - (index + 1) / episodes)
                details = _q_episode(sim, model, target, optimizer, replay, rng, epsilon)
        history.append({"episode": index + 1, "epsilon": epsilon, **details})
        _progress(resume, model, optimizer, rng, history, protocol,
                  {"target": target.state_dict(), "replay": list(replay)})
    save_checkpoint(output, {"state_dict": model.state_dict(), "history": history, "phase_width": width,
                             "episodes": episodes, "protocol": protocol})
    print(f"{network.name} {branch} seed {seed}: {episodes} episodes saved", flush=True)
