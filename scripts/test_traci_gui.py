"""Live TraCI <-> SUMO-GUI Handshake & Environment Verification Script.

Usage (Windows VS Code terminal):
  python scripts/test_traci_gui.py --gui
  python scripts/test_traci_gui.py --headless

Verifies:
1. SUMO_HOME environment variable & tools/traci importability.
2. Live TraCI socket connection to sumo-gui (or sumo headless).
3. Traffic light 'J0' control, mandatory YELLOW -> ALL_RED clearance, and vehicle telemetry readback.
Saves structured handshake report to results/traci_gui_handshake.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone


def run_traci_gui_handshake(use_gui: bool = True, steps: int = 150) -> int:
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        tools_dir = os.path.join(sumo_home, "tools")
        if os.path.isdir(tools_dir) and tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)

    binary = "sumo-gui" if use_gui else "sumo"
    binary_path = shutil.which(binary)
    if not binary_path and sumo_home:
        candidate = os.path.join(sumo_home, "bin", f"{binary}.exe" if os.name == "nt" else binary)
        if os.path.exists(candidate):
            binary_path = candidate

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": sys.platform,
        "sumo_home": sumo_home,
        "binary_requested": binary,
        "binary_resolved": binary_path,
        "traci_connected": False,
        "traci_version": None,
        "tls_ids": [],
        "steps_executed": 0,
        "max_vehicles_observed": 0,
        "signal_phase_switched": False,
        "yellow_clearance_verified": False,
        "status": "FAIL",
        "error": None,
    }

    try:
        if not binary_path:
            raise FileNotFoundError(
                f"'{binary}' executable not found in PATH or SUMO_HOME ({sumo_home}). "
                "Install Eclipse SUMO and verify SUMO_HOME points to the installed root folder."
            )

        import traci
        from backend.sumo_controller import SUMOTraCIController

        ctrl = SUMOTraCIController(
            sumo_cfg="sumo/intersection.sumocfg",
            use_gui=use_gui,
            seed=42,
            require_trained_gnn=False,
        )
        ctrl.start()
        report["traci_connected"] = True
        report["traci_version"] = list(traci.getVersion())
        report["tls_ids"] = list(traci.trafficlight.getIDList())

        max_vehs = 0
        for step_idx in range(steps):
            frame = ctrl.step()
            max_vehs = max(max_vehs, len(frame["vehicles"]))
            if step_idx == 95 and ctrl.can_switch_phase():
                ctrl.request_phase_switch()

        report["steps_executed"] = steps
        report["max_vehicles_observed"] = max_vehs
        report["signal_phase_switched"] = ctrl.executed_switches >= 1
        report["yellow_clearance_verified"] = ctrl.yellow_transitions >= 1 and ctrl.all_red_transitions >= 1
        report["status"] = (
            "PASS"
            if (report["traci_connected"] and report["signal_phase_switched"] and report["yellow_clearance_verified"])
            else "WARN"
        )
        ctrl.close()
    except Exception as exc:
        report["error"] = str(exc)

    os.makedirs("results", exist_ok=True)
    with open("results/traci_gui_handshake.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== TraCI <-> SUMO-GUI Handshake Report ===")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true", default=True, help="Launch sumo-gui (default)")
    parser.add_argument("--headless", action="store_true", help="Run headless sumo instead of sumo-gui")
    parser.add_argument("--steps", type=int, default=150)
    args = parser.parse_args()
    sys.exit(run_traci_gui_handshake(use_gui=not args.headless, steps=args.steps))
