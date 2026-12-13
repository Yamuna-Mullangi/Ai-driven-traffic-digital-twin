"""Phase 1 — Task 4: Separate Unit-Preserving Loaders for External Datasets (METR-LA, NGSIM, ERA5).

Strictly isolates each external benchmark dataset in its native units and sampling
frequency without downloading duplicates or synthesizing fake replacements when files
are not present on disk.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFESTS_DIR = ROOT_DIR / "data" / "manifests"


@dataclass(frozen=True)
class ExternalDatasetSpec:
    name: str
    native_units: Dict[str, str]
    sampling_frequency_hz: float
    sampling_interval_sec: float
    expected_columns: List[str]
    source_reference: str


METR_LA_SPEC = ExternalDatasetSpec(
    name="METR-LA Highway Speeds",
    native_units={"speed": "mph", "distance": "meters/km", "time": "ISO-8601 timestamp"},
    sampling_frequency_hz=1.0 / 300.0,
    sampling_interval_sec=300.0,
    expected_columns=["timestamp (index)", "207 LA sensor speed columns"],
    source_reference="Los Angeles County loop detectors (Li et al., ICLR 2018)",
)

NGSIM_SPEC = ExternalDatasetSpec(
    name="NGSIM Microscopic Vehicle Trajectories",
    native_units={
        "Local_X": "feet",
        "Local_Y": "feet",
        "v_Vel": "ft/s",
        "v_Acc": "ft/s^2",
        "v_length": "feet",
        "v_Width": "feet",
        "Global_Time": "milliseconds since epoch",
    },
    sampling_frequency_hz=10.0,
    sampling_interval_sec=0.1,
    expected_columns=[
        "Vehicle_ID",
        "Frame_ID",
        "Total_Frames",
        "Global_Time",
        "Local_X",
        "Local_Y",
        "v_Vel",
        "v_Acc",
        "Lane_ID",
    ],
    source_reference="FHWA Next Generation Simulation (US-101 / I-80 / Lankershim)",
)

ERA5_SPEC = ExternalDatasetSpec(
    name="ERA5 Reanalysis Surface Meteorology",
    native_units={
        "t2m": "Kelvin (K)",
        "tp": "meters (m cumulative hourly precipitation)",
        "u10": "m/s",
        "v10": "m/s",
        "visibility_m": "meters (optional visibility proxy)",
    },
    sampling_frequency_hz=1.0 / 3600.0,
    sampling_interval_sec=3600.0,
    expected_columns=["time", "t2m", "tp", "u10", "v10"],
    source_reference="Copernicus C3S / ECMWF ERA5 single-levels hourly reanalysis",
)


def load_metr_la(data_path: str | Path, meta_path: str | Path | None = None) -> Dict[str, Any]:
    """Loads METR-LA (.h5 or .csv) preserving native mph units and 5-min sampling."""
    p = Path(data_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"METR-LA file not found at '{p}'. Download genuine dataset before running METR-LA pipeline."
        )
    df = pd.read_hdf(p) if p.suffix.lower() in (".h5", ".hdf5") else pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index)
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()

    meta_df = None
    if meta_path is not None:
        mp = Path(meta_path)
        if not mp.is_file():
            raise FileNotFoundError(f"METR-LA sensor metadata not found at '{mp}'.")
        meta_df = pd.read_csv(mp)

    return {
        "spec": asdict(METR_LA_SPEC),
        "dataframe": df,
        "meta": meta_df,
        "rows": int(len(df)),
        "num_sensors": int(df.shape[1]),
        "missing_pct": round(100.0 * float(df.isna().sum().sum()) / max(1, df.size), 4),
    }


def load_ngsim(csv_path: str | Path) -> Dict[str, Any]:
    """Loads NGSIM trajectories preserving native US customary units (ft, ft/s) and 10 Hz cadence."""
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"NGSIM trajectory CSV not found at '{p}'. Provide official FHWA NGSIM CSV."
        )
    df = pd.read_csv(p)
    missing_cols = [c for c in NGSIM_SPEC.expected_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"NGSIM CSV missing required columns: {missing_cols}")

    df = df.sort_values(["Vehicle_ID", "Frame_ID"]).reset_index(drop=True)
    return {
        "spec": asdict(NGSIM_SPEC),
        "dataframe": df,
        "rows": int(len(df)),
        "unique_vehicles": int(df["Vehicle_ID"].nunique()),
        "missing_pct": round(100.0 * float(df.isna().sum().sum()) / max(1, df.size), 4),
    }


def load_era5(file_path: str | Path) -> Dict[str, Any]:
    """Loads ERA5 meteorological reanalysis (.csv or .nc/.nc4) preserving SI units & 1 h interval."""
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"ERA5 dataset not found at '{p}'. Export hourly ERA5 CSV or NetCDF from Copernicus CDS."
        )
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    elif p.suffix.lower() in (".nc", ".nc4"):
        import xarray as xr

        ds = xr.open_dataset(p)
        df = ds.to_dataframe().reset_index()
    else:
        raise ValueError(f"Unsupported ERA5 file format: {p.suffix}")

    missing_cols = [c for c in ERA5_SPEC.expected_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"ERA5 data missing required SI fields: {missing_cols}")

    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    return {
        "spec": asdict(ERA5_SPEC),
        "dataframe": df,
        "rows": int(len(df)),
        "missing_pct": round(100.0 * float(df.isna().sum().sum()) / max(1, df.size), 4),
    }


def export_external_loader_manifest() -> Dict[str, Any]:
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "isolation_policy": "Each external loader keeps datasets strictly separate with native units and sampling frequencies preserved.",
        "loaders": {
            "metr_la": {**asdict(METR_LA_SPEC), "local_present": (ROOT_DIR / "data" / "metr-la.h5").exists()},
            "ngsim": {**asdict(NGSIM_SPEC), "local_present": (ROOT_DIR / "data" / "ngsim_trajectories.csv").exists()},
            "era5": {**asdict(ERA5_SPEC), "local_present": (ROOT_DIR / "data" / "era5_weather.csv").exists()},
        },
    }
    out = MANIFESTS_DIR / "external_datasets_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = export_external_loader_manifest()
    print(json.dumps(m, indent=2))
