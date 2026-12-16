"""Local six-junction SUMO service. The API runs inference and replay only."""
import asyncio
import csv
from dataclasses import dataclass, field
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .controllers import simulate_episode
from .pressure import RULES
from .scenarios import Network
from .simulation import Simulation

PROJECT = Path(__file__).resolve().parent.parent
ARTIFACTS = Path(os.environ.get("NEXUSTWIN_RESEARCH_ARTIFACTS", PROJECT / "results/predictive_signal_study"))
GRID = Path(os.environ.get("NEXUSTWIN_RESEARCH_GRID", PROJECT / "sumo/research_grid"))
MODELS = ARTIFACTS / "grid/models"
RESULT_DIR = PROJECT / "results/research_dashboard"
LEARNED = ("local_ppo", "gnn_persistence_ppo", "gnn_lstm_ppo", "dueling_ddqn", "mplight_style")
LOCAL_ORIGINS = {f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in (3000, 5173)}
app = FastAPI(title="NexusTwin Six-Junction Research Twin")
app.add_middleware(CORSMiddleware, allow_origins=sorted(LOCAL_ORIGINS), allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"])


class RunRequest(BaseModel):
    seed: int = Field(default=9101, ge=1, le=2**31 - 1)
    scenario: Literal["normal", "surge", "incident", "rain"] = "normal"
    controller: str = "max_pressure"
    baseline: str | None = None


@dataclass
class Run:
    id: str
    config: RunRequest
    stop: Event = field(default_factory=Event)
    status: str = "starting"
    error: str | None = None
    latest: dict | None = None
    completed: list = field(default_factory=list)


mutex = Lock()
active: Run | None = None


def _option_set():
    choices = list(RULES)
    for name in LEARNED:
        if (MODELS / f"{name}_42.pt").is_file():
            choices.append(name)
    return choices


def _views():
    with mutex:
        return {
            "run_id": active.id if active else None,
            "status": active.status if active else "idle",
            "error": active.error if active else None,
            "latest": active.latest if active else None,
            "completed": [item["metrics"] for item in active.completed] if active else [],
        }


def _publish(run, frame):
    with mutex:
        run.latest = frame
    return not run.stop.wait(0.12)


def _drive(run):
    try:
        import traci
        with mutex:
            run.status = "running"
        strategies = [arm for arm in (run.config.controller, run.config.baseline) if arm]
        for strategy in strategies:
            if run.stop.is_set():
                break
            with TemporaryDirectory() as temporary:
                scenario = Network("grid", GRID, 240)
                with Simulation(traci, scenario, run.config.seed, run.config.scenario, temporary) as sim:
                    predictor, actor = None, None
                    path = MODELS / "lane_forecast.pt"
                    if path.is_file() or strategy in LEARNED:
                        import torch
                        from .learning import LanePredictor

                        torch.set_num_threads(1)
                        if path.is_file():
                            predictor = LanePredictor(path, sim.lanes)
                        if strategy in LEARNED:
                            from .study import load_actor

                            actor = load_actor(sim, strategy, MODELS / f"{strategy}_42.pt", ARTIFACTS / "reference")
                    frames, timings = simulate_episode(sim, strategy, predictor, actor, lambda frame: _publish(run, frame))
                metrics = {"controller": strategy, "seed": run.config.seed, "scenario": run.config.scenario,
                           "full_duration": len(frames) == 48, **timings, **sim.statistics()}
            with mutex:
                run.completed.append({"metrics": metrics, "frames": frames})
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        output = RESULT_DIR / f"{run.id}.json"
        from .study import write_json

        write_json(output, {"run_id": run.id, "runs": run.completed})
        with mutex:
            run.status = "stopped" if run.stop.is_set() else "finished"
    except Exception as error:
        with mutex:
            run.status, run.error = "error", str(error)


@app.get("/api/research/options")
def options():
    return {"controllers": _option_set(), "forecast_available": (MODELS / "lane_forecast.pt").is_file(),
            "scenario_types": ["normal", "surge", "incident", "rain"]}


@app.get("/api/research/status")
def status():
    return _views()


@app.post("/api/research/start", status_code=202)
def start(request: RunRequest):
    global active
    if request.controller not in _option_set() or (request.baseline is not None and request.baseline not in _option_set()):
        raise HTTPException(422, "Controller unavailable. Check its Kaggle checkpoint.")
    if request.controller == request.baseline:
        raise HTTPException(422, "Select two different controllers")
    with mutex:
        if active and active.status in ("starting", "running"):
            raise HTTPException(409, "A simulation is running")
        active = Run(uuid4().hex, request)
        run = active
    Thread(target=_drive, args=(run,), daemon=True, name="nexustwin-research-sumo").start()
    return {"run_id": run.id, "status": "starting"}


@app.post("/api/research/stop")
def stop():
    with mutex:
        if not active or active.status not in ("starting", "running"):
            raise HTTPException(409, "There is no active SUMO run")
        active.stop.set()
    return {"stop_requested": True}


@app.get("/api/research/replay")
def replay():
    with mutex:
        return {"run_id": active.id if active else None, "runs": list(active.completed) if active else []}


@app.get("/api/research/export", response_class=PlainTextResponse)
def export():
    data = replay()
    if not data["runs"]:
        raise HTTPException(404, "Finish a run before exporting traces")
    output = StringIO()
    writer = None
    for run in data["runs"]:
        for frame in run["frames"]:
            for item in frame["junctions"]:
                metadata = {key: value for key, value in frame.items() if key != "junctions"}
                row = {"run_id": data["run_id"], "full_duration": run["metrics"]["full_duration"], **metadata, **item}
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    return PlainTextResponse(output.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": 'attachment; filename="nexustwin-six-junction-decisions.csv"',
    })


@app.websocket("/ws/research")
async def websocket(socket: WebSocket):
    if socket.headers.get("origin") and socket.headers["origin"] not in LOCAL_ORIGINS:
        await socket.close(code=1008)
        return
    await socket.accept()
    last = None
    try:
        while True:
            status = _views()
            key = (status["run_id"], status["status"], id(status["latest"]), len(status["completed"]))
            if key != last:
                await socket.send_json(status)
                last = key
            try:
                await asyncio.wait_for(socket.receive_text(), timeout=0.1)
            except TimeoutError:
                continue
    except WebSocketDisconnect:
        return
