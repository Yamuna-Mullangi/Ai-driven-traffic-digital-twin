"""Validate the local Eclipse SUMO installation referenced by SUMO_HOME.

Checks `os.environ['SUMO_HOME']`, `.env`, and `.env.example`, verifies that the
target directory exists, checks for core binaries (`sumo.exe`, `sumo-gui.exe`,
`netconvert.exe` on Windows or their POSIX equivalents) and `tools/traci`, and
executes `sumo --version` to confirm reachability.

Usage:
  python scripts/validate_sumo_install.py
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_env_key(file_path: Path, target_key: str) -> str | None:
    if not file_path.is_file():
        return None
    for raw_line in file_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == target_key:
            cleaned = value.strip().strip('"').strip("'")
            return cleaned.replace("\\\\", "\\")
    return None


def main() -> int:
    is_windows = platform.system().lower().startswith("win")
    exe_ext = ".exe" if is_windows else ""

    env_val = os.environ.get("SUMO_HOME", "").strip().strip('"').strip("'")
    dotenv_val = read_env_key(ROOT / ".env", "SUMO_HOME")
    example_val = read_env_key(ROOT / ".env.example", "SUMO_HOME")

    print(f"OS Platform            : {platform.system()} {platform.release()}")
    print(f"ENV SUMO_HOME          : {env_val or '<unset>'}")
    print(f".env SUMO_HOME         : {dotenv_val or '<not set / no .env>'}")
    print(f".env.example SUMO_HOME : {example_val or '<not set>'}")

    candidate = env_val or dotenv_val or example_val
    if not candidate:
        print("\n[FAIL] SUMO_HOME is not configured in environment, .env, or .env.example.")
        return 1

    sumo_dir = Path(candidate)
    print(f"\nValidating path: {sumo_dir}")
    if not sumo_dir.is_dir():
        print(f"[FAIL] Directory does not exist on this machine: {sumo_dir}")
        if is_windows:
            print("Hint: Run `powershell -ExecutionPolicy Bypass -File scripts/fix_sumo_home_env.ps1` to auto-detect SUMO and update .env.")
        else:
            print("Hint: This looks like a non-Windows environment; install Eclipse SUMO or run this script on your local Windows machine.")
        return 1

    required_rel_paths = [
        Path("bin") / f"sumo{exe_ext}",
        Path("bin") / f"sumo-gui{exe_ext}",
        Path("bin") / f"netconvert{exe_ext}",
        Path("tools") / "traci" / "__init__.py",
    ]

    all_ok = True
    for rel in required_rel_paths:
        full = sumo_dir / rel
        exists = full.is_file()
        status = "OK" if exists else "MISSING"
        print(f"  [{status:7s}] {full}")
        if not exists:
            all_ok = False

    sumo_bin = sumo_dir / "bin" / f"sumo{exe_ext}"
    if sumo_bin.is_file():
        try:
            proc = subprocess.run(
                [str(sumo_bin), "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            first_line = (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr).strip() else ""
            if proc.returncode == 0:
                print(f"  [OK     ] Executable check: {first_line}")
            else:
                print(f"  [FAIL   ] `{sumo_bin} --version` exited with code {proc.returncode}")
                all_ok = False
        except Exception as exc:
            print(f"  [FAIL   ] Could not invoke `{sumo_bin}`: {exc}")
            all_ok = False

    on_path = shutil.which(f"sumo-gui{exe_ext}")
    print(f"  [{'OK     ' if on_path else 'WARN   '}] PATH lookup for sumo-gui{exe_ext}: {on_path or 'not on PATH (will use SUMO_HOME/bin)'}")

    if all_ok:
        print("\n[PASS] Eclipse SUMO installation is reachable and all required binaries + TraCI tools are present.")
        return 0

    print("\n[FAIL] One or more required SUMO binaries/tools are missing.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
