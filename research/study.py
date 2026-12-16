"""Freeze models, run the matched benchmark, and export reproducible study outputs."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

from .controllers import simulate_episode
from .pressure import RULES
from .scenarios import (
    CALIBRATION_SEEDS, DECISION, Network, REFERENCE_SHA, RESCO_REVISION, STRESS, TEST_SEEDS,
    TRAIN_SEEDS, attach_cologne, digest,
)
from .simulation import Simulation

PPO_ARMS = ("local_ppo", "gnn_persistence_ppo", "gnn_lstm_ppo")
Q_ARMS = ("dueling_ddqn", "mplight_style")
MATCHED_CONTRASTS = (
    ("gnn_lstm_ppo", "gnn_persistence_ppo"),
    ("gated_pressure", "max_pressure"),
    ("gated_pressure", "guarded_pressure"),
    ("guarded_pressure", "predictive_pressure"),
)


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def csv_table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def extract_reference(archive_path, target):
    keys = ("graph_encoder/marl_grid_gnn.pt", "grid_forecast/grid_queue_lstm.pt")
    if digest(archive_path) != REFERENCE_SHA:
        raise ValueError("The six-junction reference archive differs from the verified Kaggle version")
    with zipfile.ZipFile(archive_path) as archive:
        for key in keys:
            path = target / key
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(key) as source, path.open("wb") as file:
                shutil.copyfileobj(source, file)


def load_actor(sim, mode, path, reference, protocol=None):
    from .learning import GridActor, MatchedGridFeatures, QActor, Q_MODELS
    from models.rl_agents import PPOActorCritic
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    if protocol is not None and data["protocol"] != protocol:
        raise ValueError(f"Checkpoint protocol mismatch: {path}")
    if mode in PPO_ARMS:
        actor = PPOActorCritic(data["state_width"], 2, 64).eval()
        actor.load_state_dict(data["state_dict"], strict=True)
        return GridActor(actor, mode, MatchedGridFeatures(reference), digest(path))
    width = max(len(phases) for phases in sim.phases.values())
    if width != data["phase_width"]:
        raise ValueError("Signal phase dimensions differ from Q checkpoint")
    actor = Q_MODELS[mode](width).eval()
    actor.load_state_dict(data["state_dict"], strict=True)
    return QActor(actor, digest(path))


def _paired_delta(rows, candidate, base, field, rng):
    """Bootstrap crossed training seeds and matched scenario seeds as separate clusters."""
    from collections import defaultdict
    indexed = defaultdict(dict)
    for row in rows:
        if row["controller"] in (candidate, base):
            indexed[row["controller"]][row["training_seed"], row["scenario"], row["seed"]] = row[field]
    def panel(arm):
        arm_rows = indexed[arm]
        training = sorted({key[0] for key in arm_rows})
        scenarios = sorted({key[1] for key in arm_rows})
        seeds = sorted({key[2] for key in arm_rows})
        values = np.asarray([[[arm_rows[fit, scene, seed] for seed in seeds] for scene in scenarios]
                             for fit in training], dtype=float)
        return training, scenarios, seeds, values

    left, scenes, seeds, a = panel(candidate)
    right, scenes_right, seeds_right, b = panel(base)
    if scenes != scenes_right or seeds != seeds_right or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    mean = float(a.mean() - b.mean())
    if len(seeds) < 2 or (left != [0] and len(left) < 2) or (right != [0] and len(right) < 2):
        return {"delta": mean, "ci95_low": None, "ci95_high": None, "paired_p_conditional": None,
                "training_blocks": max(len(left), len(right)),
                "traffic_blocks": len(seeds)}
    replicates = []
    for _ in range(4000):
        traffic = rng.integers(len(seeds), size=len(seeds))
        one = rng.integers(len(left), size=len(left))
        two = one if left == right else rng.integers(len(right), size=len(right))
        replicates.append(a[one][:, :, traffic].mean() - b[two][:, :, traffic].mean())
    limits = np.percentile(replicates, [2.5, 97.5])
    from scipy.stats import wilcoxon

    # The signed-rank test treats the fixed set of trained policies as given.
    per_traffic_seed = np.round(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1)), 10)
    p = float(wilcoxon(per_traffic_seed).pvalue) if np.any(per_traffic_seed) else 1.0
    return {"delta": mean, "ci95_low": float(limits[0]), "ci95_high": float(limits[1]), "paired_p_conditional": p,
            "training_blocks": max(len(left), len(right)), "traffic_blocks": len(seeds)}


def evaluate(client, network, directory, test_seeds, training_seeds, reference, protocol):
    from .learning import LanePredictor

    cases = directory / "cases"
    cases.mkdir(exist_ok=True)
    models = directory / "models"
    rows = []
    for mode in (*RULES, *Q_ARMS, *(PPO_ARMS if network.name == "grid" else ())):
        for training_seed in ((0,) if mode in RULES else training_seeds):
            model_path = models / f"{mode}_{training_seed}.pt"
            checkpoint = None if mode in RULES else digest(model_path)
            for scene in STRESS:
                for seed in test_seeds:
                    key = f"{mode}_{training_seed}_{scene}_{seed}"
                    result_file = cases / f"{key}.json"
                    if result_file.exists():
                        saved = json.loads(result_file.read_text(encoding="utf-8"))
                        if saved["protocol"] != protocol or saved["row"]["controller_checkpoint"] != checkpoint:
                            raise ValueError(f"Stale evaluation output {key}")
                        rows.append(saved["row"])
                        continue
                    with TemporaryDirectory() as temporary:
                        with Simulation(client, network, seed, scene, temporary) as sim:
                            predictor = LanePredictor(models / "lane_forecast.pt", sim.lanes)
                            actor = load_actor(sim, mode, model_path, reference, protocol) if checkpoint is not None else None
                            frames, runtime = simulate_episode(sim, mode, predictor, actor)
                        row = {"network": network.name, "scenario": scene, "seed": seed, "controller": mode,
                               "training_seed": training_seed, "controller_checkpoint": checkpoint,
                               "forecast_checkpoint": predictor.checkpoint, **runtime, **sim.statistics()}
                    rows.append(row)
                    write_json(result_file, {"protocol": protocol, "row": row})
                    if seed == test_seeds[0] and training_seed in (0, training_seeds[0]):
                        replay = directory / "replays" / f"{mode}_{scene}.json"
                        replay.parent.mkdir(exist_ok=True)
                        write_json(replay, {"frames": frames, "metrics": row})
        print(f"{network.name} evaluation complete for {mode}", flush=True)
    demands = {}
    for row in rows:
        key = (row["scenario"], row["seed"])
        signature = (row["demand_sha256"], row["scheduled_demand"])
        if demands.setdefault(key, signature) != signature:
            raise ValueError(f"Unmatched demand schedule at {network.name}, {key}")
    csv_table(directory / "per_episode.csv", rows)
    return rows


def report(output, rows, pilot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    group_fields = ("completed_travel_sec", "p95_completed_travel_sec", "completed_wait_sec", "mean_queue",
                    "finished", "departed_unfinished", "waiting_to_enter", "completion_fraction",
                    "co2_kg", "fuel_kg", "receiving_lane_seconds_at_capacity", "collisions", "teleports", "p95_inference_ms")
    summary, comparisons = [], []
    rng = np.random.default_rng(20261216)
    for network, items in rows.items():
        for mode in dict.fromkeys(row["controller"] for row in items):
            for scenario in (*STRESS, "all"):
                group = [row for row in items if row["controller"] == mode and (scenario == "all" or row["scenario"] == scenario)]
                def average(field):
                    values = [row[field] for row in group if row[field] is not None]
                    return float(np.mean(values)) if values else None
                summary.append({"network": network, "controller": mode, "scenario": scenario, "rollouts": len(group),
                                **{field: average(field) for field in group_fields}})
        modes = {item["controller"] for item in items}
        for candidate, baseline in MATCHED_CONTRASTS:
            if not {candidate, baseline} <= modes:
                continue
            for metric in ("completed_travel_sec", "completion_fraction", "mean_queue", "completed_wait_sec"):
                delta = _paired_delta(items, candidate, baseline, metric, rng)
                comparisons.append({"network": network, "controller": candidate, "baseline": baseline, "metric": metric,
                                    **(delta or {}), "status": "pilot" if pilot else ("unavailable" if delta is None else "estimated")})
    family = sorted(
        (row for row in comparisons if row["metric"] == "completed_travel_sec"
         and row.get("paired_p_conditional") is not None and not pilot),
        key=lambda row: row["paired_p_conditional"],
    )
    previous = 0.0
    for rank, row in enumerate(family):
        previous = max(previous, min(1.0, (len(family) - rank) * row["paired_p_conditional"]))
        row["primary_p_holm_conditional"] = previous
    csv_table(output / "summary.csv", summary)
    csv_table(output / "paired_effects.csv", comparisons)
    write_json(output / "benchmark.json", {"mode": "pilot" if pilot else "study", "episodes": sum(map(len, rows.values())),
                                           "summary": summary, "paired_effects": comparisons})
    fig, axes = plt.subplots(1, len(rows), squeeze=False, figsize=(8 * len(rows), 4.5))
    for ax, (network, _) in zip(axes[0], rows.items(), strict=True):
        all_items = [item for item in summary if item["network"] == network and item["scenario"] == "all"]
        data = sorted((row for row in all_items if row["completed_travel_sec"] is not None),
                      key=lambda row: row["completed_travel_sec"], reverse=True)
        ax.barh([row["controller"].replace("_", " ") for row in data],
                [row["completed_travel_sec"] for row in data], color="#158679")
        ax.set_xlabel("Mean completed-trip travel time (seconds)")
        ax.set_title(f"{network.capitalize()} · {'smoke pilot' if pilot else 'frozen holdout'}")
    fig.tight_layout()
    fig.savefig(output / "travel_time.png", dpi=180)
    plt.close(fig)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--reference", type=Path, required=True, help="Verified original six-junction Kaggle ZIP")
    args.add_argument("--pilot", action="store_true", help="Small pipeline verification; never use pilot metrics as paper findings")
    args.add_argument("--network", choices=("grid", "cologne", "both"), default="both")
    args.add_argument("--cologne-dir", type=Path, help="Existing, pinned Cologne3 directory")
    config = args.parse_args()
    kaggle = Path("/kaggle/working")
    if not kaggle.is_dir() or not Path("/kaggle/input").is_dir():
        raise SystemExit("Run this training command on Kaggle.")
    import torch
    try:
        import libsumo as client
    except ImportError:
        import traci as client
    from .train import fit_forecast, fit_ppo, fit_q

    torch.set_num_threads(1)
    suffix = f"{'pilot' if config.pilot else 'study'}_{config.network}"
    training = (42,) if config.pilot else TRAIN_SEEDS
    testing = (9101, 9102) if config.pilot else TEST_SEEDS
    episodes = 2 if config.pilot else 60
    output = kaggle / f"nexustwin_predictive_signals_{suffix}"
    output.mkdir(exist_ok=True)
    project = Path(__file__).resolve().parent.parent
    reference = output / "reference"
    extract_reference(config.reference, reference)
    networks = {}
    if config.network in ("grid", "both"):
        networks["grid"] = Network("grid", project / "sumo/research_grid", 120 if config.pilot else 240)
    if config.network in ("cologne", "both"):
        cologne = config.cologne_dir or (output / "network_cologne")
        attach_cologne(cologne)
        networks["cologne"] = Network("cologne", cologne, 150 if config.pilot else 3600)

    for network in networks.values():
        copy_at = output / "network" / network.name
        copy_at.mkdir(parents=True, exist_ok=True)
        for asset in network.directory.iterdir():
            if asset.is_file():
                shutil.copy2(asset, copy_at / asset.name)
    protocol = {
        "profile": "pilot" if config.pilot else "study", "networks": {
            k: {"duration_s": n.duration, "source_inputs": {p.name: digest(p) for p in sorted(n.directory.iterdir()) if p.is_file()}}
            for k, n in networks.items()
        },
        "software": {"sumo": subprocess.check_output(["sumo", "--version"], text=True).splitlines()[0],
                     "torch": str(torch.__version__), "interface": client.__name__},
        "code": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "original_assets_sha256": REFERENCE_SHA, "resco_revision": RESCO_REVISION, "decision_interval": DECISION,
        "training_fit_seeds": list(training), "training_sim_seed_range": [8601, 8600 + episodes],
        "forecast_fit_seed_range": [8101, 8104 if config.pilot else 8116],
        "forecast_calibration_seeds": list(CALIBRATION_SEEDS), "test_seeds": list(testing),
        "episodes": episodes, "scenarios": list(STRESS), "primary_metric": "completed_travel_sec",
        "guardrail": "completion_fraction", "phase_green_s": [8, 45], "yellow_s": 3, "all_red_s": 1,
        "matched_demand": "Route schedules materialized before simulation and verified by SHA-256",
        "forecast_weight": 0.5, "minimum_matured_errors": 3, "queue_and_fuel_metrics_are_secondary": True,
        "baseline_note": "MPLight-style phase competition is an adaptation, not a reproduction of either team.",
    }
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != protocol:
        raise ValueError(f"Study inputs changed. Preserve the prior outputs before starting a new version: {output}")
    write_json(manifest, protocol)
    rows = {}
    for key, network in networks.items():
        directory = output / key
        models = directory / "models"
        models.mkdir(parents=True, exist_ok=True)
        fit_forecast(client, network, models / "lane_forecast.pt", protocol, config.pilot)
        for seed in training:
            for branch in (*Q_ARMS, *(PPO_ARMS if key == "grid" else ())):
                path = models / f"{branch}_{seed}.pt"
                if path.exists():
                    saved = torch.load(path, weights_only=True, map_location="cpu")
                    if saved["protocol"] != protocol or saved["episodes"] != episodes:
                        raise ValueError(f"Wrong study checkpoint: {path}")
                    continue
                if branch in PPO_ARMS:
                    fit_ppo(client, network, path, reference, branch, seed, episodes, protocol)
                else:
                    fit_q(client, network, path, branch, seed, episodes, protocol)
        rows[key] = evaluate(client, network, directory, testing, training, reference, protocol)
    report(output, rows, config.pilot)
    archive = shutil.make_archive(str(output), "zip", root_dir=output)
    with zipfile.ZipFile(archive) as file:
        if file.testzip() is not None:
            raise ValueError("Archive integrity check failed")
    print(f"STUDY_COMPLETE {sum(map(len, rows.values()))} full {suffix} episodes | {archive}", flush=True)


if __name__ == "__main__":
    main()
