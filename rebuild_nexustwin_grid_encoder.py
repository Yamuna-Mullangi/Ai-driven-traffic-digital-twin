from pathlib import Path
import csv
import sys

import numpy as np
import torch

SEED = 42
EPISODES = 60
DECISION_SEC = 5.0
STEPS = 48
WEATHER = ("clear", "clear", "rain", "fog")
SETTINGS = {
    "seed": SEED, "episodes": EPISODES, "steps": STEPS,
    "decision_sec": DECISION_SEC, "weather": WEATHER,
}


def save_checkpoint(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def collect_episode(env, junctions, graph, policy):
    trajectories = [[] for _ in junctions]
    graph_inputs, graph_targets = [], []
    queues, waits = [], []

    try:
        obs = env.reset()
        for step in range(STEPS):
            with torch.no_grad():
                messages, _ = graph(torch.tensor(obs, dtype=torch.float32))
            states = np.concatenate((obs, messages.numpy()), axis=1)
            allowed = [bool(env.fsms[j].can_switch()) for j in junctions]
            samples = [
                policy.select_action(
                    torch.tensor(states[i], dtype=torch.float32),
                    deterministic=False,
                    allow_switch=flag,
                )
                for i, flag in enumerate(allowed)
            ]

            actions = {j: samples[i][0] for i, j in enumerate(junctions)}
            next_obs, rewards, info = env.step_decision(
                actions, decision_sec=DECISION_SEC
            )
            queues.append(info["total_queue"])
            waits.append(info["total_wait"])
            graph_inputs.append(obs.copy())
            graph_targets.append(next_obs[:, :2].copy())

            for i, junction in enumerate(junctions):
                action, log_prob, value = samples[i]
                trajectories[i].append((
                    states[i].copy(), action, log_prob, rewards[junction],
                    value, step == STEPS - 1, allowed[i],
                ))
            obs = next_obs
    finally:
        env.close()

    transitions = [row for trajectory in trajectories for row in trajectory]
    buffers = [list(column) for column in zip(*transitions)]
    return buffers, graph_inputs, graph_targets, queues, waits


def main():
    project = Path.cwd()
    for relative in (
        "backend/marl_sumo_env.py", "models/gnn_encoder.py",
        "models/rl_agents.py", "sumo/grid_2x2.sumocfg",
    ):
        if not (project / relative).is_file():
            raise FileNotFoundError(f"Run from the project root. Missing {relative}")
    sys.path.insert(0, str(project))

    from backend.marl_sumo_env import MultiIntersectionSUMOEnv
    from models.gnn_encoder import GRID_2X2_JUNCTIONS, MultiIntersectionGridGNN
    from models.rl_agents import PPOActorCritic, PPOTrainer

    output = project / "artifacts/local_recovery/phase03_corrected_ppo"
    checkpoints = output / "checkpoints"
    logs = output / "logs"
    metrics = output / "metrics"
    for folder in (checkpoints, logs, metrics):
        folder.mkdir(parents=True, exist_ok=True)
    resume = logs / "graph_ppo_resume.pt"

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    graph = MultiIntersectionGridGNN(in_dim=8, hidden_dim=32, out_dim=8)
    graph_optimizer = torch.optim.Adam(graph.parameters(), lr=5e-3)
    graph_loss_fn = torch.nn.MSELoss()
    policy = PPOActorCritic(state_dim=16, action_dim=2, hidden_dim=64)
    trainer = PPOTrainer(policy, lr=3e-4, gamma=0.96, gae_lambda=0.95, clip_eps=0.2)

    start_episode, history = 1, []
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["settings"] != SETTINGS:
            raise RuntimeError(f"Resume settings differ: {resume}")
        graph.load_state_dict(saved["graph"])
        graph.eval()
        graph_optimizer.load_state_dict(saved["graph_optimizer"])
        policy.load_state_dict(saved["policy"])
        trainer.optimizer.load_state_dict(saved["policy_optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        name, keys, position, has_gauss, cached = saved["numpy_rng"]
        np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
        start_episode, history = saved["episode"] + 1, saved["history"]
        print(f"Resuming after episode {start_episode - 1}", flush=True)

    print("Training device: CPU", flush=True)
    print(f"Output directory: {output}", flush=True)

    for episode in range(start_episode, EPISODES + 1):
        weather = WEATHER[(episode - 1) % len(WEATHER)]
        env = MultiIntersectionSUMOEnv(
            seed=SEED + episode * 19, weather=weather, coop_weight=0.35
        )
        buffers, inputs, targets, queues, waits = collect_episode(
            env, GRID_2X2_JUNCTIONS, graph, policy
        )

        gx = torch.tensor(np.array(inputs, dtype=np.float32))
        gy = torch.tensor(np.array(targets, dtype=np.float32))
        graph.train()
        for _ in range(5):
            graph_optimizer.zero_grad()
            _, predicted = graph(gx)
            graph_loss = graph_loss_fn(predicted, gy)
            graph_loss.backward()
            graph_optimizer.step()
        graph.eval()

        stats = trainer.update(*buffers[:-1], allow_switches=buffers[-1])
        record = {
            "episode": episode,
            "weather": weather,
            "mean_network_queue": round(float(np.mean(queues)), 3),
            "mean_network_wait": round(float(np.mean(waits)), 3),
            "gnn_spillback_rmse": round(float(np.sqrt(graph_loss.item())), 4),
            **stats,
        }
        history.append(record)

        if episode % 5 == 0 or episode == EPISODES:
            name, keys, position, has_gauss, cached = np.random.get_state()
            save_checkpoint({
                "settings": SETTINGS, "episode": episode, "history": history,
                "graph": graph.state_dict(), "graph_optimizer": graph_optimizer.state_dict(),
                "policy": policy.state_dict(), "policy_optimizer": trainer.optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "numpy_rng": (name, keys.tolist(), position, has_gauss, cached),
            }, resume)
            print(
                f"Episode {episode}/{EPISODES} | {weather} | "
                f"queue={record['mean_network_queue']:.3f}",
                flush=True,
            )

    graph_path = checkpoints / "marl_grid_gnn.pt"
    policy_path = checkpoints / "marl_grid_mappo.pt"
    save_checkpoint({
        "state_dict": graph.state_dict(),
        "junctions": list(GRID_2X2_JUNCTIONS),
        "trained": True, "episodes": EPISODES, "seed": SEED,
    }, graph_path)
    save_checkpoint({
        "state_dict": policy.state_dict(), "state_dim": 16,
        "junctions": list(GRID_2X2_JUNCTIONS),
        "episodes": EPISODES, "seed": SEED,
    }, policy_path)
    with (metrics / "marl_grid_training_history.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    print(f"Completed {len(history)} episodes")
    print(f"Saved encoder: {graph_path}")
    print(f"Saved policy: {policy_path}")


if __name__ == "__main__":
    main()