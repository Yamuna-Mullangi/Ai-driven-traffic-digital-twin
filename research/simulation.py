"""Shared SUMO runtime for cloud experiments and lightweight desktop inference."""
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from .pressure import Movement
from .scenarios import DECISION, Network, digest, materialize_demand


@dataclass
class Signal:
    states: tuple
    phase: int = 0
    age: float = 0.0
    remaining: float = 0.0
    target: int = 0
    stage: str = "green"
    switches: int = 0

    def request(self, client, junction, target):
        if target == self.phase or self.stage != "green" or self.age < 8 - 1e-6:
            return False
        self.target, self.stage, self.remaining = target, "yellow", 3.0
        client.trafficlight.setRedYellowGreenState(
            junction, "".join("y" if color in "Gg" else "r" for color in self.states[self.phase])
        )
        self.switches += 1
        return True

    def tick(self, client, junction, dt):
        if self.stage == "green":
            self.age += dt
            return
        self.remaining -= dt
        if self.remaining > 1e-6:
            return
        if self.stage == "yellow":
            self.stage, self.remaining = "all-red", 1.0
            client.trafficlight.setRedYellowGreenState(junction, "r" * len(self.states[self.phase]))
            return
        self.phase, self.age, self.stage = self.target, 0.0, "green"
        client.trafficlight.setRedYellowGreenState(junction, self.states[self.phase])


class Simulation:
    def __init__(self, client, network: Network, seed, scenario, directory, binary=None):
        self.api = client
        self.network = network
        self.seed = seed
        self.scenario = scenario
        self.directory = Path(directory)
        self.binary = binary or shutil.which("sumo")
        if not self.binary:
            raise RuntimeError("SUMO executable is missing. Add it to PATH or supply its absolute path.")
        self.started = False
        self.arrived = 0
        self.clock_start = network.begin
        self.output = self.directory.resolve()
        self.train_topology = None

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        args = [
            self.binary, "-c", str(self.network.config.resolve()), "--seed", str(self.seed),
            "--no-step-log", "true", "--no-warnings", "true", "--collision.check-junctions", "true",
            "--summary-output", str(self.output / "summary.xml"),
            "--tripinfo-output", str(self.output / "trips.xml"),
            "--tripinfo-output.write-unfinished", "true", "--device.emissions.probability", "1",
            "--emissions.volumetric-fuel", "false",
        ]
        routes = self.directory / "matched_demand.rou.xml"
        self.requested = materialize_demand(self.network, self.seed, self.scenario, routes)
        args.extend(["--route-files", str(routes.resolve())])
        self.api.start(args)
        self.started = True
        self.clock_start = self.api.simulation.getTime()
        try:
            self.discover()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        if self.started:
            self.api.close()
            self.started = False

    def discover(self):
        client = self.api
        ids = tuple(sorted(client.trafficlight.getIDList()))
        if self.network.name == "grid":
            self.train_topology = json.loads((self.network.directory / "topology.json").read_text())
            if ids != tuple(self.train_topology["junction_order"]):
                raise ValueError(f"Unexpected six-junction signals {ids}")
        if self.network.name == "cologne" and len(ids) != 3:
            raise ValueError(f"Unexpected Cologne3 signals {ids}")
        controlled = {key: client.trafficlight.getControlledLinks(key) for key in ids}
        incoming = {source for links in controlled.values() for group in links for source, _, _ in group}
        receiving = {dest for links in controlled.values() for group in links for _, dest, _ in group}
        self.lanes = tuple(sorted(incoming | receiving))
        self.requested_demand_sha = digest(self.directory / "matched_demand.rou.xml")
        indices = {lane: i for i, lane in enumerate(self.lanes)}
        self.signals, self.phases, self.positions = {}, {}, {}
        self.lanes_at_signal = {}
        for key, links in controlled.items():
            if self.train_topology:
                edges = self.train_topology["inbound_edges"][key]
                axes = ("NS", "EW")
                states = tuple("".join(
                    "G" if group and client.lane.getEdgeID(group[0][0]) in {edges[d] for d in axis} else "r"
                    for group in links
                ) for axis in axes)
            else:
                active = client.trafficlight.getProgram(key)
                plan = next(logic for logic in client.trafficlight.getAllProgramLogics(key)
                            if logic.programID == active)
                states = tuple(dict.fromkeys(phase.state for phase in plan.phases
                                             if any(c in "Gg" for c in phase.state)
                                             and not any(c in "Yy" for c in phase.state)))
            if len(states) < 2 or any(len(state) != len(links) for state in states):
                raise ValueError(f"Unsupported phase plan at {key}")
            destinations = {}
            for group in links:
                for source, dest, _ in group:
                    destinations.setdefault(source, set()).add(dest)
            self.phases[key] = tuple(
                tuple(Movement(indices[source], indices.get(dest), 1.0 / len(destinations[source]))
                      for light, group in zip(state, links, strict=True) if light in "Gg"
                      for source, dest in sorted({(a, b) for a, b, _ in group}))
                for state in states
            )
            self.lanes_at_signal[key] = sorted(indices[lane] for lane in destinations)
            self.signals[key] = Signal(states)
            self.positions[key] = list(client.junction.getPosition(key))
            client.trafficlight.setRedYellowGreenState(key, states[0])
        self.dt = client.simulation.getDeltaT()
        if abs(round(DECISION / self.dt) * self.dt - DECISION) > 1e-6:
            raise ValueError("SUMO sampling interval does not support the decision clock")
        if self.scenario == "rain":
            for lane in self.lanes:
                client.lane.setMaxSpeed(lane, client.lane.getMaxSpeed(lane) * 0.78)
        downstream = sorted({
            link.outgoing for phases in self.phases.values() for moves in phases for link in moves
            if link.outgoing is not None
        })
        if not downstream:
            raise ValueError("Incident scenarios require at least one receiving lane")
        self.receiving = downstream
        self.incident = self.lanes[downstream[self.seed % len(downstream)]]
        self.incident_speed = client.lane.getMaxSpeed(self.incident)
        self.incident_active = False
        self.edges = sorted({client.lane.getEdgeID(lane) for lane in self.lanes})
        self.lane_green = {
            lane: [(junction, i) for junction, groups in controlled.items() for i, group in enumerate(groups)
                   if any(source == lane for source, _, _ in group)] for lane in self.lanes
        }

    def features(self):
        lane_api = self.api.lane
        return np.array([
            (lane_api.getLastStepHaltingNumber(lane), lane_api.getLastStepOccupancy(lane) / 100,
             max(0, lane_api.getLastStepMeanSpeed(lane)) / 14,
             float(any(self.signals[junction].stage == "green"
                       and self.signals[junction].states[self.signals[junction].phase][index] in "Gg"
                       for junction, index in self.lane_green[lane])))
            for lane in self.lanes
        ], dtype=np.float32)

    def grid_features(self):
        edges_api = self.api.edge
        rows = []
        for junction, signal in self.signals.items():
            edges = self.train_topology["inbound_edges"][junction]
            def axis(directions, get):
                return sum(get(edges[direction]) for direction in directions)
            rows.append([
                axis("NS", edges_api.getLastStepHaltingNumber), axis("EW", edges_api.getLastStepHaltingNumber),
                min(1.0, axis("NS", edges_api.getWaitingTime) / 120),
                min(1.0, axis("EW", edges_api.getWaitingTime) / 120),
                min(1.0, np.mean([edges_api.getLastStepMeanSpeed(edge) for edge in edges.values()]) / 14),
                float(signal.phase == 0 and signal.stage == "green"), min(1.0, signal.age / 45), 0.0,
            ])
        return np.asarray(rows, dtype=np.float32)

    def step(self, targets):
        start = self.api.simulation.getTime() - self.clock_start
        tick_count = round(DECISION / self.dt)
        if self.scenario == "incident":
            active = self.network.duration / 3 <= start < self.network.duration * 2 / 3
            if active != self.incident_active:
                # Leave the lane traversable at a crawl. Existing vehicles can clear it.
                self.api.lane.setMaxSpeed(self.incident, 0.1 if active else self.incident_speed)
                self.incident_active = active
        executed = {key: signal.request(self.api, key, targets[key]) for key, signal in self.signals.items()}
        for _ in range(tick_count):
            for key, signal in self.signals.items():
                signal.tick(self.api, key, self.dt)
                if signal.stage == "green" and signal.age >= 45 - 1e-6:
                    signal.request(self.api, key, (signal.phase + 1) % len(signal.states))
                    executed[key] = True
            self.api.simulationStep()
            self.arrived += self.api.simulation.getArrivedNumber()
        return executed

    def statistics(self):
        if self.started:
            raise RuntimeError("Close SUMO before reading its trip files")
        final = ET.parse(self.directory / "summary.xml").getroot()[-1].attrib
        trips = ET.parse(self.directory / "trips.xml").getroot().findall("tripinfo")
        departed = [trip for trip in trips if float(trip.get("depart")) >= 0]
        finished = [trip for trip in departed if float(trip.get("arrival")) >= 0]
        if len(finished) != self.arrived or self.arrived != int(final["arrived"]):
            raise ValueError("SUMO trip and arrival totals differ")
        def aggregates(attribute):
            return [float(trip.get(attribute)) for trip in finished]
        duration, waiting = aggregates("duration"), aggregates("waitingTime")
        total = len(departed) + int(final["waiting"])
        emissions = [trip.find("emissions") for trip in departed]
        return {
            "completed_travel_sec": float(np.mean(duration)) if duration else None,
            "p95_completed_travel_sec": float(np.percentile(duration, 95)) if duration else None,
            "completed_wait_sec": float(np.mean(waiting)) if waiting else None,
            "finished": len(finished), "departed": len(departed), "scheduled_demand": self.requested,
            "demand_sha256": self.requested_demand_sha,
            "departed_unfinished": len(departed) - len(finished),
            "waiting_to_enter": int(final["waiting"]), "completion_fraction": len(finished) / total if total else None,
            "switches": sum(signal.switches for signal in self.signals.values()),
            "co2_kg": sum(float(item.get("CO2_abs")) for item in emissions) / 1e6,
            "fuel_kg": sum(float(item.get("fuel_abs")) for item in emissions) / 1e6,
            "collisions": int(final.get("collisions", "0")),
            "teleports": int(final.get("teleports", "0")),
        }
