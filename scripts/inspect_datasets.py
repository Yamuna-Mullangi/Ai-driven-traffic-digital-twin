"""Phase 1 — Task 1: Automated Dataset Validation & Statistical Inspection Pipeline.

Inspects all existing primary datasets without modifying or downloading duplicates:
  - data/PEMS-BAY.csv
  - data/PEMS-BAY-META.csv
  - data/dataset_b_microscopic_trajectories.csv
  - data/dataset_c_weather_aligned.csv
Plus secondary reference CSVs if present on disk (sumo_lstm_trajectories.csv,
processed/sumo_intersection_telemetry.csv).

Computes exact rows, columns, attribute names, dtypes, missing-value percentages,
duplicate counts, IQR/domain outlier counts, min, max, mean, std, units, and
sampling frequencies, exporting structured JSON/Markdown artifacts to:
  - experiments/dataset_quality/dataset_validation_report.json
  - experiments/dataset_quality/DATASET_VALIDATION_REPORT.md
  - data/manifests/dataset_inventory_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MANIFESTS_DIR = DATA_DIR / "manifests"
QUALITY_DIR = ROOT_DIR / "experiments" / "dataset_quality"


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _infer_time_frequency(series: pd.Series, parse_datetime: bool) -> Dict[str, Any]:
    if parse_datetime:
        ts = pd.to_datetime(series, errors="coerce")
        valid = ts.dropna()
        diffs = valid.diff().dropna()
        mode_delta = diffs.mode().iloc[0] if len(diffs) else pd.Timedelta(0)
        return {
            "time_column": str(series.name),
            "start": str(valid.iloc[0]) if len(valid) else None,
            "end": str(valid.iloc[-1]) if len(valid) else None,
            "monotonic_increasing": bool(valid.is_monotonic_increasing),
            "duplicate_timestamps": int(valid.duplicated().sum()),
            "nominal_frequency": str(mode_delta),
            "nominal_step_seconds": float(mode_delta.total_seconds()),
            "irregular_gap_count": int((diffs != mode_delta).sum()),
            "parse_failures": int(ts.isna().sum()),
        }
    vals = pd.to_numeric(series, errors="coerce").dropna()
    diffs = np.round(np.diff(vals.to_numpy(dtype=np.float64)), 4)
    unique_d, counts_d = np.unique(diffs, return_counts=True) if len(diffs) else (np.array([0.0]), np.array([0]))
    mode_step = float(unique_d[np.argmax(counts_d)]) if len(diffs) else 0.0
    return {
        "time_column": str(series.name),
        "start_s": float(vals.iloc[0]) if len(vals) else None,
        "end_s": float(vals.iloc[-1]) if len(vals) else None,
        "monotonic_increasing": bool(vals.is_monotonic_increasing),
        "duplicate_timestamps": int(vals.duplicated().sum()),
        "nominal_step_seconds": mode_step,
        "irregular_gap_count": int(np.sum(np.abs(diffs - mode_step) > 1e-3)) if len(diffs) else 0,
    }


def _numeric_column_stats(col: pd.Series) -> Dict[str, Any]:
    s = pd.to_numeric(col, errors="coerce")
    valid = s.dropna()
    n_total = len(s)
    n_missing = int(s.isna().sum())
    if len(valid) == 0:
        return {
            "dtype": str(col.dtype),
            "missing_count": n_missing,
            "missing_pct": round(100.0 * n_missing / max(1, n_total), 4),
            "iqr_outlier_count": 0,
            "z3_outlier_count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
        }
    arr = valid.to_numpy(dtype=np.float64)
    q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    iqr = q3 - q1
    iqr_low, iqr_high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_outliers = int(np.sum((arr < iqr_low) | (arr > iqr_high)))
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr))
    z3_outliers = int(np.sum(np.abs((arr - mean_v) / std_v) > 3.0)) if std_v > 1e-9 else 0
    return {
        "dtype": str(col.dtype),
        "missing_count": n_missing,
        "missing_pct": round(100.0 * n_missing / max(1, n_total), 4),
        "iqr_outlier_count": iqr_outliers,
        "z3_outlier_count": z3_outliers,
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
    }


def inspect_pems_bay_csv(path: Path) -> Dict[str, Any]:
    df = pd.read_csv(path)
    ts_col = df.columns[0]
    sensor_cols = list(df.columns[1:])
    vals = df[sensor_cols].to_numpy(dtype=np.float64)

    n_rows, n_cols = df.shape
    total_cells = n_rows * len(sensor_cols)
    nan_count = int(np.isnan(vals).sum())
    zero_count = int((vals == 0.0).sum())

    # Vectorized IQR + Z>3 across all 325 sensor columns
    q1 = np.percentile(vals, 25, axis=0)
    q3 = np.percentile(vals, 75, axis=0)
    iqr = q3 - q1
    iqr_outliers = int(np.sum((vals < (q1 - 1.5 * iqr)) | (vals > (q3 + 1.5 * iqr))))
    col_means = np.mean(vals, axis=0)
    col_stds = np.std(vals, axis=0)
    z3_outliers = int(np.sum(np.abs((vals - col_means) / np.where(col_stds < 1e-9, 1.0, col_stds)) > 3.0))

    return {
        "file": str(path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "sha256": _sha256_file(path),
        "size_bytes": int(path.stat().st_size),
        "rows": int(n_rows),
        "columns": int(n_cols),
        "attribute_names_preview": [str(ts_col), f"{sensor_cols[0]}..{sensor_cols[-1]} ({len(sensor_cols)} sensor IDs)"],
        "sensor_count": len(sensor_cols),
        "dtypes_summary": {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
        "missing_nan_count": nan_count,
        "missing_nan_pct": round(100.0 * nan_count / max(1, n_rows * n_cols), 4),
        "zero_speed_dropout_count": zero_count,
        "zero_speed_dropout_pct": round(100.0 * zero_count / max(1, total_cells), 4),
        "duplicate_rows": int(df.duplicated().sum()),
        "iqr_outlier_cells": iqr_outliers,
        "z3_outlier_cells": z3_outliers,
        "global_summary": {
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        },
        "units": "miles per hour (mph); index column is ISO datetime string",
        "time_info": _infer_time_frequency(df[ts_col], parse_datetime=True),
        "intended_module": "Highway speed forecasting & 325-node spatial GNN (strictly decoupled from SUMO intersection RL)",
    }


def inspect_tabular_csv(
    path: Path,
    time_col: Optional[str],
    parse_datetime: bool,
    units_desc: str,
    intended_module: str,
) -> Dict[str, Any]:
    df = pd.read_csv(path)
    n_rows, n_cols = df.shape
    total_cells = max(1, n_rows * n_cols)
    missing_total = int(df.isna().sum().sum())

    per_column: Dict[str, Any] = {}
    total_iqr_outliers = 0
    total_z3_outliers = 0
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            st = _numeric_column_stats(s)
            total_iqr_outliers += st["iqr_outlier_count"]
            total_z3_outliers += st["z3_outlier_count"]
            per_column[str(col)] = st
        else:
            miss = int(s.isna().sum())
            per_column[str(col)] = {
                "dtype": str(s.dtype),
                "missing_count": miss,
                "missing_pct": round(100.0 * miss / max(1, n_rows), 4),
                "unique_count": int(s.nunique(dropna=True)),
            }

    return {
        "file": str(path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "sha256": _sha256_file(path),
        "size_bytes": int(path.stat().st_size),
        "rows": int(n_rows),
        "columns": int(n_cols),
        "attribute_names": [str(c) for c in df.columns],
        "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
        "missing_nan_count": missing_total,
        "missing_nan_pct": round(100.0 * missing_total / total_cells, 4),
        "duplicate_rows": int(df.duplicated().sum()),
        "iqr_outlier_cells_total": int(total_iqr_outliers),
        "z3_outlier_cells_total": int(total_z3_outliers),
        "units": units_desc,
        "time_info": _infer_time_frequency(df[time_col], parse_datetime=parse_datetime)
        if time_col and time_col in df.columns
        else {"static_table": True},
        "intended_module": intended_module,
        "per_column": per_column,
    }


def run_validation() -> Dict[str, Any]:
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)

    datasets: List[Dict[str, Any]] = []

    pems_csv = DATA_DIR / "PEMS-BAY.csv"
    if pems_csv.exists():
        datasets.append(inspect_pems_bay_csv(pems_csv))

    pems_meta = DATA_DIR / "PEMS-BAY-META.csv"
    if pems_meta.exists():
        datasets.append(
            inspect_tabular_csv(
                pems_meta,
                time_col=None,
                parse_datetime=False,
                units_desc="sensor_id (int); Latitude/Longitude (deg); Abs_PM & Length (mi); Lanes (count)",
                intended_module="Spatial sensor graph construction & sensor-ID alignment",
            )
        )

    ds_b = DATA_DIR / "dataset_b_microscopic_trajectories.csv"
    if ds_b.exists():
        datasets.append(
            inspect_tabular_csv(
                ds_b,
                time_col="sim_time_s",
                parse_datetime=False,
                units_desc="sim_time_s (s); avg_speed_kmh (km/h); avg_wait_s (s); queues/vehicles (count); throughput_vph (veh/h); co2_rate_gps (g/s); fuel_rate_mlps (mL/s)",
                intended_module="Microscopic intersection telemetry & forecasting reference",
            )
        )

    ds_c = DATA_DIR / "dataset_c_weather_aligned.csv"
    if ds_c.exists():
        datasets.append(
            inspect_tabular_csv(
                ds_c,
                time_col="sim_time_s",
                parse_datetime=False,
                units_desc="sim_time_s (s); precipitation_mm_h (mm/h); visibility_m (m); temperature_c (degC); humidity_pct (%); wind_speed_ms (m/s); physics factors (dimensionless)",
                intended_module="Weather-aligned physics & emissions calibration",
            )
        )

    sumo_lstm = DATA_DIR / "sumo_lstm_trajectories.csv"
    if sumo_lstm.exists():
        datasets.append(
            inspect_tabular_csv(
                sumo_lstm,
                time_col="sim_time",
                parse_datetime=False,
                units_desc="sim_time (s); queues/counts (veh); avg_speed_mps (m/s); avg_speed_kmh (km/h); phase_ns & weather_code (categorical codes)",
                intended_module="Native SUMO intersection LSTM training & validation",
            )
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": datasets,
    }

    json_out = QUALITY_DIR / "dataset_validation_report.json"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest_out = MANIFESTS_DIR / "dataset_inventory_manifest.json"
    manifest_summary = {
        "generated_at_utc": report["generated_at_utc"],
        "files": [
            {
                "file": d["file"],
                "sha256": d["sha256"],
                "rows": d["rows"],
                "columns": d["columns"],
                "missing_nan_pct": d["missing_nan_pct"],
                "duplicate_rows": d["duplicate_rows"],
            }
            for d in datasets
        ],
    }
    manifest_out.write_text(json.dumps(manifest_summary, indent=2), encoding="utf-8")

    # Human-readable Markdown summary
    md_lines = [
        "# Phase 1 Automated Dataset Validation Report",
        "",
        f"Generated UTC: `{report['generated_at_utc']}`",
        "",
        "## Summary Table",
        "",
        "| Dataset File | Rows | Cols | NaN Missing (%) | Special Dropouts | Duplicates | IQR Outliers | Frequency |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for d in datasets:
        drop = (
            f"{d['zero_speed_dropout_count']} zeros ({d['zero_speed_dropout_pct']}%)"
            if "zero_speed_dropout_count" in d
            else "—"
        )
        iqr_o = d.get("iqr_outlier_cells", d.get("iqr_outlier_cells_total", 0))
        t_info = d["time_info"]
        freq = (
            "Static"
            if t_info.get("static_table")
            else f"{t_info.get('nominal_step_seconds', 0)} s (gaps={t_info.get('irregular_gap_count', 0)})"
        )
        md_lines.append(
            f"| `{d['file']}` | {d['rows']:,} | {d['columns']} | {d['missing_nan_pct']}% | {drop} | {d['duplicate_rows']} | {iqr_o:,} | {freq} |"
        )
    md_lines.append("")
    for d in datasets:
        md_lines.append(f"### `{d['file']}`")
        md_lines.append(f"- **SHA-256:** `{d['sha256']}`")
        md_lines.append(f"- **Units:** {d['units']}")
        md_lines.append(f"- **Intended Module:** {d['intended_module']}")
        if "global_summary" in d:
            gs = d["global_summary"]
            md_lines.append(
                f"- **Global Values:** min={gs['min']}, max={gs['max']}, mean={gs['mean']}, std={gs['std']} (Z>3 outliers={d['z3_outlier_cells']:,})"
            )
        else:
            md_lines.append(f"- **Attributes ({len(d['attribute_names'])}):** `{', '.join(d['attribute_names'])}`")
            md_lines.append("| Column | Dtype | Missing (%) | IQR Outliers | Z>3 Outliers | Min | Max | Mean | Std |")
            md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
            for cname, cinfo in d["per_column"].items():
                if "min" in cinfo:
                    md_lines.append(
                        f"| `{cname}` | `{cinfo['dtype']}` | {cinfo['missing_pct']}% | {cinfo['iqr_outlier_count']} | {cinfo['z3_outlier_count']} | {cinfo['min']} | {cinfo['max']} | {cinfo['mean']} | {cinfo['std']} |"
                    )
                else:
                    md_lines.append(
                        f"| `{cname}` | `{cinfo['dtype']}` | {cinfo['missing_pct']}% ({cinfo['missing_count']}) | — | — | — | — | unique={cinfo['unique_count']} | — |"
                    )
        md_lines.append("")

    md_out = QUALITY_DIR / "DATASET_VALIDATION_REPORT.md"
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[Phase 1 Validation] Wrote {json_out}, {md_out}, and {manifest_out}")
    return report


if __name__ == "__main__":
    run_validation()
