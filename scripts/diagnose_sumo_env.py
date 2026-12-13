"""Diagnostic script to verify SUMO_HOME and Windows SUMO binaries.

Reads the `SUMO_HOME` environment variable (falling back to `.env` if unset),
verifies that the directory exists on the system, explicitly checks for
`bin/sumo.exe` and `bin/sumo-gui.exe` (plus `tools/traci`), and prints a clear
PASS/FAIL diagnostic report.

Usage:
  python scripts/diagnose_sumo_env.py
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _read_dotenv_sumo_home() -> str | None:
    env_file = ROOT_DIR / ".env"
    if not env_file.is_file():
        return None
    for raw_line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.strip() == "SUMO_HOME":
            return val.strip().strip('"').strip("'").replace("\\\\", "\\")
    return None


def main() -> int:
    print("=== SUMO Environment Diagnostic ===")
    print(f"Platform       : {platform.system()} {platform.release()}")

    env_sumo_home = os.environ.get("SUMO_HOME", "").strip().strip('"').strip("'")
    dotenv_sumo_home = _read_dotenv_sumo_home()
    source = "environment variable" if env_sumo_home else (".env file" if dotenv_sumo_home else "unset")
    sumo_home = env_sumo_home or dotenv_sumo_home or ""

    print(f"SUMO_HOME      : {sumo_home or '<unset>'} (source: {source})")

    if not sumo_home:
        print("\n[FAIL] SUMO_HOME is not set in the environment or .env.")
        print("Fix: Set SUMO_HOME to your Eclipse SUMO folder (e.g., C:\\Program Files (x86)\\Eclipse\\Sumo)")
        print("     or run `powershell -ExecutionPolicy Bypass -File scripts/fix_sumo_home_env.ps1`.")
        return 1

    sumo_dir = Path(sumo_home)
    dir_exists = sumo_dir.is_dir()
    print(f"Directory Check: {'PASS' if dir_exists else 'FAIL'} ({sumo_dir})")

    if not dir_exists:
        print("\n[FAIL] The SUMO_HOME directory does not exist on this system.")
        return 1

    checks = [
        ("sumo.exe", sumo_dir / "bin" / "sumo.exe"),
        ("sumo-gui.exe", sumo_dir / "bin" / "sumo-gui.exe"),
        ("tools/traci", sumo_dir / "tools" / "traci" / "__init__.py"),
    ]

    all_passed = True
    for label, path in checks:
        ok = path.is_file()
        print(f"Check {label:12s}: {'PASS' if ok else 'FAIL'} -> {path}")
        if not ok:
            all_passed = False

    sumo_exe = sumo_dir / "bin" / "sumo.exe"
    if sumo_exe.is_file():
        try:
            proc = subprocess.run(
                [str(sumo_exe), "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            version_line = (proc.stdout or proc.stderr).strip().splitlines()[0]
            if proc.returncode == 0:
                print(f"Binary Execution: PASS -> {version_line}")
            else:
                print(f"Binary Execution: FAIL (exit code {proc.returncode})")
                all_passed = False
        except Exception as exc:
            print(f"Binary Execution: FAIL ({exc})")
            all_passed = False

    print()
    if all_passed:
        print("[PASS] SUMO simulation environment is correctly configured and ready.")
        return 0

    print("[FAIL] SUMO simulation environment is incomplete; see FAIL items above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
