"""Versioned scenario inputs. Study seeds and artifacts are isolated from earlier runs."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

RESCO_REVISION = "f1ed9a174f8de41fc9d8689373b836bc882570dc"
DECISION = 5
STRESS = ("normal", "surge", "incident", "rain")
TRAIN_SEEDS = (42, 108, 256, 512, 1024)
CALIBRATION_SEEDS = (8401, 8402, 8403, 8404)
TEST_SEEDS = tuple(range(9101, 9111))
REFERENCE_SHA = "088d459e3696b9cddd4d7368c6bd27bc5145610e534a4fc94c98ac1d7d83e53e"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Network:
    name: str
    directory: Path
    duration: int

    @property
    def config(self):
        stem = "grid_2x3" if self.name == "grid" else "cologne3"
        return self.directory / f"{stem}.sumocfg"

    @property
    def begin(self):
        time = ET.parse(self.config).getroot().find("time/begin")
        return float(time.get("value")) if time is not None else 0.0

    @property
    def route(self):
        inputs = ET.parse(self.config).getroot().find("input")
        names = inputs.find("route-files").get("value").split(",")
        if len(names) != 1:
            raise ValueError(f"Expected one demand source in {self.config.name}")
        return self.directory / names[0]


def attach_cologne(target):
    destination = Path(target).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "cologne3.sumocfg").is_file():
        return
    # A sparse checkout keeps benchmark traffic assets identical to the pinned release.
    source = destination.parent / "_resco_source"
    relative = Path("resco_benchmark/environments/cologne3")
    if not (source / ".git").is_dir():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                        "https://github.com/Pi-Star-Lab/RESCO.git", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "sparse-checkout", "set", str(relative)], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--detach", RESCO_REVISION], check=True)
    for path in sorted((source / relative).iterdir(), key=lambda item: item.suffix == ".sumocfg"):
        shutil.copy2(path, destination / path.name)


def materialize_demand(network, seed, scenario, output):
    """Give every controller in a block the same exogenous departure schedule."""
    tree = ET.parse(network.route)
    root = tree.getroot()
    start = network.begin + network.duration / 3
    stop = network.begin + network.duration * 2 / 3
    additions = []
    normal_rng, surge_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    for item in list(root):
        if item.tag in ("vehicle", "trip"):
            depart = float(item.get("depart"))
            if scenario == "surge" and start <= depart < stop:
                extra = deepcopy(item)
                extra.set("id", "surge_" + item.get("id"))
                extra.set("depart", str(depart + 0.1))
                additions.append(extra)
        elif item.tag == "flow":
            period = item.get("period", "")
            if not period.startswith("exp(") or not period.endswith(")"):
                raise ValueError(f"Unexpected flow specification {period}")
            rate = float(period[4:-1])
            begin, end = float(item.get("begin")), min(float(item.get("end")), network.begin + network.duration)
            segments = [("normal", begin, end)]
            if scenario == "surge":
                segments.append(("surge", max(begin, start), min(end, stop)))
            for label, lo, hi in segments:
                if hi <= lo:
                    continue
                rng = normal_rng if label == "normal" else surge_rng
                timestamp = lo + rng.exponential(1.0 / rate)
                count = 0
                while timestamp < hi:
                    properties = {key: value for key, value in item.attrib.items()
                                  if key not in {"begin", "end", "id", "period"}}
                    additions.append(ET.Element("vehicle", {
                        **properties, "id": f"{item.get('id')}_{label}_{count}", "depart": f"{timestamp:.4f}",
                    }))
                    timestamp += rng.exponential(1.0 / rate)
                    count += 1
            root.remove(item)
    root.extend(additions)
    root[:] = sorted(root, key=lambda node: float(node.get("depart", "-1")))
    tree.write(output, encoding="UTF-8", xml_declaration=True)
    requested = sum(
        node.tag in ("vehicle", "trip") and network.begin <= float(node.get("depart")) < network.begin + network.duration
        for node in root
    )
    return requested
