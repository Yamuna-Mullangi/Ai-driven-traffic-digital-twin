"""Verify TraCI communication with a SUMO / SUMO-GUI simulation on Windows.

Imports `traci` and `sumolib`. By default it first tries to attach to an already
running SUMO instance listening on `--host:--port` (`--remote-port 8813`). If no
running instance is found (or when `--launch` is passed), it starts SUMO using the
default (`sumo/grid_2x2.sumocfg`) or user-provided `--config` file via `sumolib`
and `traci.start(...)`. It then retrieves and prints the current simulation step
and total vehicle count to confirm that the TraCI channel is operational.

Usage:
  python scripts/test_traci.py
  python scripts/test_traci.py --config sumo/grid_2x2.sumocfg --gui
  python scripts/test_traci.py --host 127.0.0.1 --port 8813
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("test_traci")

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SUMO_CFG = ROOT_DIR / "sumo" / "grid_2x2.sumocfg"


def _load_sumo_tools_path() -> str | None:
    """Resolve SUMO_HOME from environment variables or .env and add SUMO_HOME/tools to sys.path."""
    sumo_home = os.environ.get("SUMO_HOME", "").strip().strip('"').strip("'")

    if not sumo_home:
        env_file = ROOT_DIR / ".env"
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                if key.strip() == "SUMO_HOME":
                    sumo_home = val.strip().strip('"').strip("'").replace("\\\\", "\\")
                    break

    if sumo_home:
        os.environ.setdefault("SUMO_HOME", sumo_home)
        tools_dir = os.path.join(sumo_home, "tools")
        if os.path.isdir(tools_dir) and tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        return sumo_home

    return None


SUMO_HOME_RESOLVED = _load_sumo_tools_path()

try:
    import sumolib
    import traci
except ImportError as exc:
    raise SystemExit(
        "ERROR: Could not import 'traci' and 'sumolib'. Set SUMO_HOME in your Windows "
        "environment or .env (run `scripts/fix_sumo_home_env.ps1`), or install with "
        "`pip install traci sumolib`."
    ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify TraCI communication with a running or launched SUMO simulation."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_SUMO_CFG),
        help=f"Path to SUMO .sumocfg file (default: {DEFAULT_SUMO_CFG})",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Running SUMO TraCI host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8813, help="Running SUMO --remote-port (default: 8813)")
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Skip attaching to an existing remote-port server and launch SUMO directly using --config",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Use sumo-gui instead of headless sumo when launching via --config",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5,
        help="Simulation steps to advance when launching a fresh SUMO instance (default: 5)",
    )
    args = parser.parse_args()

    logger.info("Host OS: %s %s", platform.system(), platform.release())
    if SUMO_HOME_RESOLVED:
        logger.info("SUMO_HOME resolved: %s", SUMO_HOME_RESOLVED)

    launched_fresh = False
    connected = False

    if not args.launch:
        logger.info("Attempting to attach to running SUMO instance at %s:%d ...", args.host, args.port)
        try:
            traci.init(port=args.port, host=args.host, numRetries=1)
            connected = True
            logger.info("Attached to running SUMO instance via TraCI.")
        except Exception:
            logger.info("No running SUMO TraCI server found at %s:%d; falling back to launching via config.", args.host, args.port)

    if not connected:
        cfg_path = Path(args.config).resolve()
        if not cfg_path.is_file():
            raise SystemExit(f"ERROR: SUMO configuration file not found: {cfg_path}")

        binary_name = "sumo-gui" if args.gui else "sumo"
        sumo_binary = sumolib.checkBinary(binary_name)
        cmd = [sumo_binary, "-c", str(cfg_path), "--no-step-log", "true"]
        if args.gui:
            cmd.append("--start")

        logger.info("Launching SUMO via TraCI: %s", " ".join(cmd))
        traci.start(cmd)
        launched_fresh = True

    try:
        api_version, sumo_version = traci.getVersion()
        delta_t = float(traci.simulation.getDeltaT()) or 1.0

        if launched_fresh:
            for _ in range(max(1, args.steps)):
                traci.simulationStep()

        sim_time = float(traci.simulation.getTime())
        sim_step = int(round(sim_time / delta_t))
        vehicle_count = int(traci.vehicle.getIDCount())

        print(
            f"Current Simulation Step: {sim_step} (t = {sim_time:.1f}s) | "
            f"Total Vehicles in Network: {vehicle_count}"
        )
        print(
            f"[OK] TraCI communication channel is operational on {platform.system()} "
            f"(TraCI API v{api_version}, {sumo_version})."
        )
    finally:
        traci.close()
        logger.info("TraCI connection closed cleanly.")


if __name__ == "__main__":
    main()
