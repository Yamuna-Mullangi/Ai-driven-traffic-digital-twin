"""Idempotent Kaggle environment bootstrap for NexusTwin ITS notebooks.

Ensures writable working copy under /kaggle/working/nexustwin_work, output tree
under /kaggle/working/nexustwin_results, required pip packages, and headless
Eclipse SUMO + SUMO_HOME on Linux even after a Kaggle kernel restart.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working/nexustwin_work")
OUT_DIR = Path("/kaggle/working/nexustwin_results")


def find_bundle_root() -> Path:
    if (WORK_DIR / "models" / "lstm_predictor.py").is_file():
        return WORK_DIR
    candidates = [p for p in INPUT_ROOT.rglob("models") if (p / "lstm_predictor.py").is_file()]
    if not candidates:
        raise FileNotFoundError(
            "NexusTwin ITS dataset bundle not found under /kaggle/input/. "
            "Attach your uploaded dataset to this Kaggle notebook first."
        )
    return candidates[0].parent


def ensure_workspace() -> tuple[Path, Path]:
    for sub in ("checkpoints", "logs", "metrics", "plots"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    if not (WORK_DIR / "models" / "lstm_predictor.py").is_file():
        src_bundle = find_bundle_root()
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        for folder in ("backend", "models", "scripts", "configs", "sumo", "data", "experiments", "cloud_kaggle"):
            src_f = src_bundle / folder
            dst_f = WORK_DIR / folder
            if src_f.exists():
                shutil.copytree(src_f, dst_f, dirs_exist_ok=True)

    os.chdir(WORK_DIR)
    if str(WORK_DIR) not in sys.path:
        sys.path.insert(0, str(WORK_DIR))
    return WORK_DIR, OUT_DIR


def ensure_dependencies(install_sumo: bool = True) -> None:
    req_file = WORK_DIR / "cloud_kaggle" / "requirements_kaggle.txt"
    try:
        import torch_geometric  # noqa: F401
        import traci  # noqa: F401
        import sumolib  # noqa: F401
        import gymnasium  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)])

    if not install_sumo:
        return

    if shutil.which("sumo") is None:
        # Try pip eclipse-sumo first, then apt-get fallback
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "eclipse-sumo>=1.20.0"])
            import sumo as sumo_pkg
            pkg_root = Path(sumo_pkg.__file__).resolve().parent
            os.environ["SUMO_HOME"] = str(pkg_root)
            bin_dir = pkg_root / "bin"
            if bin_dir.is_dir():
                os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass

    if shutil.which("sumo") is None:
        subprocess.check_call(["apt-get", "update", "-qq"])
        subprocess.check_call(["apt-get", "install", "-y", "-qq", "sumo", "sumo-tools"])
        os.environ["SUMO_HOME"] = "/usr/share/sumo"

    if not os.environ.get("SUMO_HOME"):
        if Path("/usr/share/sumo").is_dir():
            os.environ["SUMO_HOME"] = "/usr/share/sumo"
